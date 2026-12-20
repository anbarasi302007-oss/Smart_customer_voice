"""Creates a SYNTHETIC customer feedback dataset for demos and testing.
Every row is marked is_synthetic=True. It is NOT real customer data.
Run:  python -m src.generate_data
"""
import numpy as np
import pandas as pd
from datetime import date, timedelta

from src.config import SAMPLE_FILE, COMPLAINT_CATEGORIES

PRODUCTS = ["Wireless Earbuds", "Smart Watch", "Running Shoes", "Coffee Maker", "Backpack",
            "Laptop Stand", "Meal Combo", "Online Grocery Order"]
NEG_PRODUCT_BIAS = {"Smart Watch": 0.10, "Online Grocery Order": 0.06}

OPENERS = ["", "", "Honestly,", "I ordered this last month.", "Bought this for my family.",
           "Been a customer for a while.", "First time trying this.", "Ordered this online."]

NEG = {
 "Product Quality": ["The {p} broke after just two days.", "Very poor quality, it feels cheap and flimsy.",
    "The {p} was damaged with scratches all over.", "It stopped working within a week.",
    "The material is cheap and started to tear quickly.", "The food was cold and tasted stale.",
    "A defective piece, the stitching fell apart.", "Faulty item, not as described on the page."],
 "Customer Service": ["The staff was rude and ignored my complaint.", "Customer service never replied to my emails.",
    "The support agent was unhelpful and unprofessional.", "Nobody from the support team called me back.",
    "The manager had a terrible attitude.", "The representative hung up on me twice.",
    "No response from the helpline for days."],
 "Delivery Issues": ["Delivery was very late, it took two weeks.", "The package never arrived and tracking showed nothing.",
    "My parcel was delayed again and the courier did not call.", "Shipping took forever and the order was lost in transit.",
    "The courier left the package outside in the rain.", "Dispatch was delayed by days.",
    "It was delivered to the wrong address."],
 "Pricing Problems": ["Way too expensive for what you get.", "Overpriced compared to other brands.",
    "Not worth the price at all.", "The price went up again, it is a rip off.",
    "Hidden fees made the cost much higher than advertised.", "Pricey and poor value for money."],
 "Payment Issues": ["I was charged twice and the refund is still pending.", "My card was declined even though I have funds.",
    "Payment failed but the money was deducted.", "Billing error, I was overcharged on the invoice.",
    "Still waiting for my refund after three weeks.", "The transaction failed three times."],
 "Technical Problems": ["The app keeps crashing whenever I open it.", "The website is full of bugs and errors.",
    "Cannot log in, the password reset does not work.", "The page freezes and never loads.",
    "The app glitches while I place the order.", "The OTP never came so I could not log in."],
 "User Experience": ["The app is confusing and hard to use.", "Very difficult to navigate the site, too many steps.",
    "The layout is cluttered and I could not find anything.", "The interface is complicated and not user friendly.",
    "The place was noisy and crowded.", "Long waiting time and cramped seating."],
 "Other": ["Not happy with this experience at all.", "Would not recommend to anyone.",
    "Disappointed, expected much better.", "I regret buying this."],
}
POS = ["Fantastic quality, the {p} feels very sturdy.", "The staff were friendly and very helpful.",
       "Delivery was quick and everything was well packed.", "Great value for the price.",
       "The app is smooth and easy to use.", "Payment was quick and hassle free.",
       "Support resolved my issue the same day.", "Absolutely love the {p}, will buy again.",
       "Excellent product, exceeded expectations."]
NEU = ["It is okay, nothing special.", "Average {p}, does the job.", "Decent but nothing to write home about.",
       "The {p} is fine for the price, neither good nor bad.", "Delivery was on time but the product is just average.",
       "Mixed feelings, some things good and some not.", "Works as expected, no excitement either."]
CLOSE_NEG = ["", "", "Very disappointed.", "Will not order again.", "Please fix this.", "Expected better.", "Terrible experience."]
CLOSE_POS = ["", "", "Highly recommended!", "Five stars.", "Will definitely come back.", "Thank you!"]
CLOSE_NEU = ["", "", "Might try again.", "Could be better."]

BASE_W = {"Product Quality": .25, "Customer Service": .17, "Delivery Issues": .20, "Pricing Problems": .12,
          "Payment Issues": .06, "Technical Problems": .08, "User Experience": .07, "Other": .05}


def generate(n=6000, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end = date(2026, 12, 13)
    days = 346
    start = end - timedelta(days=days - 1)
    rows = []
    for i in range(n):
        d = start + timedelta(days=int(rng.integers(0, days)))
        frac = (d - start).days / (days - 1)
        in_spike = (end - d).days < 21                      # delivery complaint spike in last 3 weeks
        p = str(rng.choice(PRODUCTS))
        p_neg = 0.22 + (0.12 if in_spike else 0) + NEG_PRODUCT_BIAS.get(p, 0)
        probs = [p_neg, 0.13, 1 - p_neg - 0.13]
        s = str(rng.choice(["Negative", "Neutral", "Positive"], p=probs))
        opener = str(rng.choice(OPENERS))
        if s == "Negative":
            w = dict(BASE_W)
            w["Pricing Problems"] *= 1 + frac * 1.5          # pricing complaints slowly rising
            if in_spike or p == "Online Grocery Order":
                w["Delivery Issues"] *= 4 if in_spike else 2
            if p == "Smart Watch":
                w["Technical Problems"] *= 2.5
            tot = sum(w.values())
            cat = str(rng.choice(COMPLAINT_CATEGORIES, p=[w[c] / tot for c in COMPLAINT_CATEGORIES]))
            issue = str(rng.choice(NEG[cat])).format(p=p)
            if rng.random() < 0.12:                          # mixed review: praise + complaint
                praise = str(rng.choice(POS)).format(p=p)
                issue = f"{praise} On the other hand, {issue[0].lower() + issue[1:]}"
            text = f"{opener} {issue} {rng.choice(CLOSE_NEG)}"
            rating = int(rng.choice([1, 1, 2]))
        elif s == "Neutral":
            text = f"{opener} {str(rng.choice(NEU)).format(p=p)} {rng.choice(CLOSE_NEU)}"
            rating = 3
        else:
            text = f"{opener} {str(rng.choice(POS)).format(p=p)} {rng.choice(CLOSE_POS)}"
            rating = int(rng.choice([4, 5, 5]))
        if rng.random() < 0.06:                              # label noise, like real star ratings
            rating = int(np.clip(rating + rng.choice([-1, 1]), 1, 5))
        rows.append({"review_id": f"R{i+1:05d}", "review_date": d.isoformat(), "product": p,
                     "rating": rating, "review_text": " ".join(text.split()), "is_synthetic": True})
    return pd.DataFrame(rows).sort_values("review_date").reset_index(drop=True)


if __name__ == "__main__":
    df = generate()
    SAMPLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SAMPLE_FILE, index=False)
    print(f"Saved {len(df)} SYNTHETIC reviews to {SAMPLE_FILE}")
    print(df.head())
