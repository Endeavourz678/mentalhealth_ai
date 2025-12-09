import sys, json
from orchestrator import handle_message

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        msg = req.get("message","")
        res = handle_message(msg)
        send({"ok":True, "result":res})
    except Exception as e:
        send({"ok":False, "error":str(e)})
