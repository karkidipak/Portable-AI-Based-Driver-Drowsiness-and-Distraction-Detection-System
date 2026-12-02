# AUTONOMOUS no-video + emergency SMS/call

- Removed `/video`, `/snapshot.jpg`, MJPEG streaming and video rendering modules.
- Camera still runs internally for AI detection; frames are not sent to Flutter or stored as footage.
- `/ws/events` sends detection events to Flutter.
- Detection events send an SMS and automated voice call to the app-registered emergency contact through Twilio.
- Same alert type has a 5-minute cooldown by default.

## Twilio setup
1. Configure a Twilio account and a phone number enabled for SMS and voice.
2. Copy `.env.example` to `.env` and keep credentials private. Load the values in PowerShell before starting the backend:
```powershell
$env:TWILIO_ACCOUNT_SID="AC..."
$env:TWILIO_AUTH_TOKEN="..."
$env:TWILIO_PHONE_NUMBER="+1..."
```
3. Trial accounts may contact only verified recipients; carrier, country, and account restrictions apply.

## Register the emergency number from Flutter
Send after the user enters and confirms the contact number:
```http
POST http://YOUR_COMPUTER_IP:8000/emergency-contact
Content-Type: application/json

{"phone_number":"+821012345678","enabled":true}
```
Use E.164 international format. For South Korea, convert local `010...` to `+8210...`. Read it with `GET /emergency-contact`; disable with `enabled:false`.

## Start
```powershell
python -m pip install -r requirements.txt
python -m uvicorn api_server:app --host 0.0.0.0 --port 8000
```
Endpoints: `/health`, `/status`, `/emergency-contact`, `/ws/events`. There is no `/video` or `/snapshot.jpg`.

**Safety:** only enable a contact who has agreed to receive automated alerts/calls. Test with your own number. A call/SMS is attempted only when the AI emits a detection event; Twilio credentials and an eligible sender/recipient are required.
