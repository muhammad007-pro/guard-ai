"""Check Telegram config: sends one text message (and a photo, if a path is given).

    python scripts/check_telegram.py [path/to/image.jpg]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import settings  # noqa: E402
from app.services.telegram import TelegramClient  # noqa: E402

if not (settings.telegram_bot_token and settings.telegram_chat_id):
    sys.exit("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID are empty in .env")

client = TelegramClient(settings.telegram_bot_token, settings.telegram_chat_id)
photo = Path(sys.argv[1]) if len(sys.argv) > 1 else None
r = client.send("вњ… Guard AI: Telegram alerts are working", photo)
ok = r.status_code == 200
# Print only the Telegram error description, never the URL (it contains the token)
print("OK" if ok else f"FAILED {r.status_code}: {r.json().get('description')}")
sys.exit(0 if ok else 1)
