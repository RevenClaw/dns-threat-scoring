# Beyond Blocklists: Detecting Zero-Day Malicious Domains Using ML

In cybersecurity, reactive defense is a losing game. Most security systems rely on static threat intelligence feeds and blocklists to flag malicious domains. But what happens if a threat actor registers a brand-new Command and Control (C2) domain 5 seconds ago? 

Static blocklists have a latency problem. They can't protect you from what they haven't seen yet.

To solve this, I built the DNS Threat Scorer—a machine learning pipeline that classifies domains as Benign or Malicious by analyzing their structural DNA on-the-fly.

Here is how I designed it and why it's different from standard lookup techniques:

---

## 1. Zero-Hour Threat Detection (String DNA Analysis)

Instead of querying a lookup database, my model extracts 7 core lexical features directly from the domain name string itself:

* **Shannon Entropy:** Measures the randomness of characters. Normal domains mirror natural language; automated malware-generated domains (DGAs) stand out instantly due to high entropy.
* **Vowel & Digit Ratios:** Human-typed domains have natural syllable patterns, whereas bot-generated domains contain erratic ratios of digits and vowels.
* **Consecutive Character Runs:** Catches domain evasion techniques where characters are repeated to bypass basic filters.

---

## 2. Microsecond Inference at the Network Edge

When handling live DNS queries, latency is everything—resolvers need responses in under 2-5 milliseconds. Heavy neural network models are too slow for this. By training a Random Forest Classifier, I kept inference lightweight. It runs in microseconds on a standard CPU, meaning it can run directly inside local DNS resolvers without slowing down traffic.

---

## 3. Explainable Security (XAI)

Nobody wants a black-box model in security. Analysts need to know why a domain was flagged. I built a Streamlit dashboard that shows the class probabilities and visualizes feature importance dynamically. If a domain gets blocked, the analyst sees exactly which characteristic (e.g., character entropy or digit ratio) triggered it.

---

## Future Roadmap:

* **Dynamic WHOIS Enrichment:** Fetching registration age & registrar reputation in the background only when the lexical score is in a warning zone.
* **Typosquatting Check:** Implementing Levenshtein Distance checks against top global domains to catch brand-spoofing phishing sites.


