AlertEye - Phone Call Reference Dataset
========================================

Add photos here (JPG / PNG / JPEG / WEBP / BMP).
No manual labeling or separate training script needed!
When you start main.py, AlertEye automatically learns visual similarity
from these photos (and detects SIMILAR phone calls, not just exact copies).

1. positive/
   - Add clear photos of REAL phone calls (phone held against left or right ear).
   - Tip: Add 15-40+ varied photos (different angles, lighting, shirts, phones, people)
     for best accuracy.

2. negative/
   - Add photos of NON-calls that cause false alarms:
     * hand resting on head / cheek / ear (NO phone)
     * earbuds / glasses / normal sitting
     * phone held in front of face / under chin / texting / chest level

3. After adding or removing photos:
   - Just restart main.py — the embedding cache updates automatically.
