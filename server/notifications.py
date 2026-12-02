"""Emergency SMS and voice-call delivery through Twilio."""
import json, os, threading, urllib.parse, urllib.request, base64
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent.parent
CONTACT_FILE=ROOT/'data'/'emergency_contact.json'
_pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix='emergency-alert'); _lock=threading.Lock(); _last={}
COOLDOWN=int(os.getenv('AUTONOMOUS_ALERT_COOLDOWN','300'))
def get_contact():
    try: return json.loads(CONTACT_FILE.read_text(encoding='utf-8'))
    except (OSError,ValueError): return {'phone_number':'','enabled':False}
def save_contact(number,enabled=True):
    number=(number or '').strip()
    if enabled and (not number.startswith('+') or not number[1:].isdigit() or len(number)<8): raise ValueError('Enter a valid international number, e.g. +821012345678.')
    CONTACT_FILE.parent.mkdir(parents=True,exist_ok=True); data={'phone_number':number,'enabled':bool(enabled)}; CONTACT_FILE.write_text(json.dumps(data,indent=2),encoding='utf-8'); return data
def _post(resource,fields):
    sid=os.getenv('TWILIO_ACCOUNT_SID','').strip(); token=os.getenv('TWILIO_AUTH_TOKEN','').strip(); sender=os.getenv('TWILIO_PHONE_NUMBER','').strip()
    if not sid or not token or not sender: raise RuntimeError('Set TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN and TWILIO_PHONE_NUMBER.')
    url=f'https://api.twilio.com/2010-04-01/Accounts/{sid}/{resource}'; req=urllib.request.Request(url,data=urllib.parse.urlencode(fields).encode(),method='POST'); req.add_header('Authorization','Basic '+base64.b64encode(f'{sid}:{token}'.encode()).decode()); req.add_header('Content-Type','application/x-www-form-urlencoded')
    with urllib.request.urlopen(req,timeout=15) as response: return response.read().decode()
def handle_detection_event(event):
    if (
        event.get('type') != 'detection_confirmed'
        or event.get('confirmed') is not True
        or event.get('event') != 'Drowsiness'
    ):
        return

    contact=get_contact()
    if not contact.get('enabled') or not contact.get('phone_number'): print('[WARN] No emergency contact enabled.',flush=True); return
    number=contact['phone_number']; kind=str(event.get('event','Driver safety alert')); details=str(event.get('details','Unsafe driving behaviour detected.')); timestamp=event.get('timestamp') or datetime.now(timezone.utc).isoformat(); message=f'AUTONOMOUS DRIVER ALERT: {kind}. {details}. Time: {timestamp}. Please check on the driver.'; key=f'{number}:{kind.lower()}'; now=datetime.now(timezone.utc).timestamp()
    with _lock:
        if now-_last.get(key,0)<COOLDOWN: print('[INFO] Emergency alert cooldown active for '+kind,flush=True); return
        _last[key]=now
    def send():
        sender=os.getenv('TWILIO_PHONE_NUMBER','').strip()
        try: _post('Messages.json',{'To':number,'From':sender,'Body':message}); print('[INFO] Emergency SMS submitted to '+number,flush=True)
        except Exception as exc: print('[ERROR] SMS failed: '+str(exc),flush=True)
        spoken='AUTONOMOUS driver safety alert. '+kind+'. '+details+'. Please check on the driver.'
        twiml='<Response><Say>'+spoken.replace('&','and').replace('<','').replace('>','')+'</Say></Response>'
        try: _post('Calls.json',{'To':number,'From':sender,'Twiml':twiml}); print('[INFO] Emergency call submitted to '+number,flush=True)
        except Exception as exc: print('[ERROR] Call failed: '+str(exc),flush=True)
    _pool.submit(send)
