import os
from twilio.rest import Client

import os
from dotenv import load_dotenv

load_dotenv()
account_sid = os.environ.get('TWILIO_ACCOUNT_SID', '')
auth_token  = os.environ.get('TWILIO_AUTH_TOKEN', '')
from_number = '+12184133586'

client = Client(account_sid, auth_token)
try:
    msg = client.messages.create(
        body='Test',
        from_=from_number,
        to='+916382820132'
    )
    print("Success:", msg.sid)
except Exception as e:
    print("Error:", e)
