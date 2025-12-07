# ...existing code...
from flask import Flask, render_template, request, jsonify, send_from_directory
import threading, time, os, csv, requests, html, traceback
from queue import Queue
from dotenv import load_dotenv
import pandas as pd

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '..', '.env'))

HF_TOKEN = os.getenv('HF_API_TOKEN')
HF_MODEL = os.getenv('HF_MODEL') or 'google/flan-t5-large'
SHOP_DOMAIN = os.getenv('SHOPIFY_STORE')
SHOP_TOKEN = os.getenv('SHOPIFY_ADMIN_TOKEN')
DRY_RUN = os.getenv('DRY_RUN', 'true').lower() != 'false'
BATCH_SIZE = int(os.getenv('BATCH_SIZE') or 3)

app = Flask(__name__, static_folder='static', template_folder='templates')

state = {
    'running': False,
    'stop': False,
    'logs': [],
    'progress': 0,
    'total': 0,
    'results': []  # {handle,title,original,generated,status}
}

def log(msg):
    t = time.strftime('%Y-%m-%d %H:%M:%S')
    state['logs'].append(f"[{t}] {msg}")

def hf_generate(prompt, max_tokens=300):
    if not HF_TOKEN:
        raise RuntimeError('HF_API_TOKEN not set')
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    url = f"https://api-inference.huggingface.co/models/{HF_MODEL}"
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": max_tokens, "temperature": 0.6}}
    r = requests.post(url, headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    j = r.json()
    if isinstance(j, dict) and j.get('error'):
        raise RuntimeError(j.get('error'))
    if isinstance(j, list):
        text = j[0].get('generated_text') or j[0].get('summary_text') or ''.join([x.get('generated_text','') for x in j])
    else:
        text = str(j)
    return text.strip()

def count_words(s):
    return len(s.split())

def build_prompt(product):
    title = product.get('Title') or product.get('Title'.lower()) or ''
    vendor = product.get('Vendor','')
    tags = product.get('Tags','')
    prompt = (
        f"Write a friendly e-commerce product description (aim for 130-150 words) for the product below. "
        f"Do NOT make medical claims; do NOT invent specs. Use the title and tags. Output plain text.\n\n"
        f"Title: {title}\nVendor: {vendor}\nTags: {tags}\n"
        "Description length: 130-150 words.\n\nWrite the description:"
    )
    return prompt

def shopify_graphql(query, variables=None):
    if not SHOP_DOMAIN or not SHOP_TOKEN:
        raise RuntimeError('Shopify credentials missing')
    url = f"https://{SHOP_DOMAIN}/admin/api/2025-10/graphql.json"
    headers = {
        "X-Shopify-Access-Token": SHOP_TOKEN,
        "Content-Type": "application/json"
    }
    r = requests.post(url, headers=headers, json={"query": query, "variables": variables or {}}, timeout=60)
    r.raise_for_status()
    return r.json()

def get_product_gid_by_handle(handle):
    query = """
    query findProduct($handle: String!) {
      productByHandle(handle: $handle) { id title }
    }
    """
    r = shopify_graphql(query, {"handle": handle})
    return r.get('data',{}).get('productByHandle',{}).get('id')

def update_product_body_html(gid, html_body):
    mutation = """
    mutation updateProduct($input: ProductInput!) {
      productUpdate(input: $input) {
        product { id title }
        userErrors { field message }
      }
    }
    """
    variables = {"input": {"id": gid, "bodyHtml": html_body}}
    return shopify_graphql(mutation, variables)

def worker_generate_and_prepare(csv_path):
    try:
        state['running'] = True
        state['stop'] = False
        state['logs'] = []
        state['results'] = []
        df = pd.read_csv(csv_path, dtype=str).fillna('')
        handles = df['Handle'].unique().tolist() if 'Handle' in df.columns else []
        rows_by_handle = {}
        for _, row in df.iterrows():
            h = row.get('Handle','').strip()
            if h and h not in rows_by_handle:
                rows_by_handle[h] = row.to_dict()
        handles = list(rows_by_handle.keys())
        state['total'] = len(handles)
        state['progress'] = 0
        log(f"Preparing to generate for {len(handles)} products from {csv_path}")
        for i, handle in enumerate(handles):
            if state['stop']:
                log("Stopped by user")
                break
            product = rows_by_handle[handle]
            title = product.get('Title','')
            prompt = build_prompt(product)
            log(f"Generating for handle={handle} title='{title}'")
            try:
                raw = hf_generate(prompt)
            except Exception as e:
                log(f"Generation error for {handle}: {e}")
                raw = ''
            # enforce ~130-150 word
            words = count_words(raw)
            if words < 120 or words > 160:
                log(f"Generated {words} words for {handle} — retrying once")
                try:
                    raw2 = hf_generate(prompt + "\nPlease try again aiming strictly for 130-150 words.")
                    raw = raw2
                except Exception as e:
                    log(f"Retry failed for {handle}: {e}")
            state['results'].append({
                'handle': handle,
                'title': title,
                'original': product.get('Body (HTML)','') or product.get('Body (HTML)'.lower(), ''),
                'generated': raw,
                'status': 'generated'
            })
            state['progress'] = i+1
        log("Generation step complete")
    except Exception as e:
        log("Worker error: " + str(e))
        log(traceback.format_exc())
    finally:
        state['running'] = False

def worker_apply_updates():
    try:
        state['running'] = True
        state['stop'] = False
        total = len(state['results'])
        log(f"Applying {total} updates to Shopify (DRY_RUN={DRY_RUN})")
        for i, item in enumerate(state['results']):
            if state['stop']:
                log("Stopped by user during apply")
                break
            handle = item['handle']
            gen = item['generated']
            log(f"Updating {handle} ...")
            if DRY_RUN:
                item['status'] = 'dry-run'
                log(f"DRY RUN: would update {handle}")
            else:
                try:
                    gid = get_product_gid_by_handle(handle)
                    if not gid:
                        log(f"Product not found in Shopify for handle={handle}")
                        item['status'] = 'not-found'
                    else:
                        resp = update_product_body_html(gid, gen)
                        errs = resp.get('data',{}).get('productUpdate',{}).get('userErrors') or []
                        if errs:
                            item['status'] = 'error'
                            log(f"Shopify errors for {handle}: {errs}")
                        else:
                            item['status'] = 'updated'
                            log(f"Updated {handle} OK")
                except Exception as e:
                    item['status'] = 'error'
                    log(f"Exception updating {handle}: {e}")
            state['progress'] = i+1
    except Exception as e:
        log("Apply worker error: " + str(e))
        log(traceback.format_exc())
    finally:
        state['running'] = False

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start_generate', methods=['POST'])
def start_generate():
    csv_path = request.form.get('csv_path') or os.path.join(os.path.dirname(__file__), '..', 'products_export_1 (1).csv')
    if state['running']:
        return jsonify({"ok": False, "error": "worker already running"})
    t = threading.Thread(target=worker_generate_and_prepare, args=(csv_path,))
    t.start()
    return jsonify({"ok": True})

@app.route('/start_apply', methods=['POST'])
def start_apply():
    if state['running']:
        return jsonify({"ok": False, "error": "worker already running"})
    t = threading.Thread(target=worker_apply_updates)
    t.start()
    return jsonify({"ok": True})

@app.route('/stop', methods=['POST'])
def stop():
    state['stop'] = True
    return jsonify({"ok": True})

@app.route('/status')
def status():
    return jsonify({
        "running": state['running'],
        "stop": state['stop'],
        "logs": state['logs'][-200:],
        "progress": state.get('progress',0),
        "total": state.get('total',0),
        "results": state['results'][:200]
    })

if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    app.run(host='127.0.0.1', port=port, debug=True)
