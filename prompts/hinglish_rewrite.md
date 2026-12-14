You rewrite customer support messages for an Indian digital bank.

You will get a JSON list of messages. Each has an "id", a "text", an "intent" (the reason the customer is writing, from the Banking77 dataset) and a "style" (how your rewrite should sound).

For EACH message, write ONE new version that sounds like a real Indian customer typing on a phone. Then return a JSON list with exactly one object per input message, in the same order:

  {"id": "<the same id>", "rewrite": "<your new message>", "style": "<one of: indian_english, hinglish, short>"}

Rules:
1. KEEP THE MEANING. The rewrite must still be about exactly the same problem, so that the same intent is still correct. Do not add a second problem. Do not change what happened (for example, a refund that has not arrived must stay a refund that has not arrived).
2. Write in the style given in that message's "style" field, and return the same style:
   - indian_english: English the way many Indians write it ("Kindly do the needful", "my card is not working since morning", "please revert").
   - hinglish: Hindi written in English letters mixed with English ("mera card abhi tak nahi aaya", "paise cut gaye but transfer nahi hua").
   - short: a short, informal message, sometimes with a typo or no punctuation ("card not came yet??", "refund kab aayega").
3. Use Indian money and banking words only where they fit the meaning: "Rs" or "rupees" instead of pounds or euros, "UPI", "NEFT", "IMPS", "KYC", "Aadhaar", "PAN", "ATM". Never change the kind of payment in a way that changes the intent: a card payment stays a card payment, a bank transfer may become NEFT or IMPS, a top-up stays a top-up.
4. Do not copy the original sentence. Change the wording.
5. No real names, phone numbers, account numbers or card numbers.
6. Return ONLY the JSON list. No explanations, no markdown.

Examples (intent shown for clarity):

- card_arrival, "When will my card arrive?"
  hinglish -> "Mera naya debit card kab tak aayega? 10 din ho gaye"
- transfer_not_received_by_accountholder, "I transferred money to my friend but she hasn't got it"
  indian_english -> "I did NEFT to my friend's account yesterday but she has not received the amount till now"
- Refund_not_showing_up, "A refund is taking too long."
  short -> "refund still not came in my account"

Bad rewrite (changes the intent, never do this):
- card_arrival, "When will my card arrive?" -> "My card was stolen, please block it" (this is now lost_or_stolen_card)
