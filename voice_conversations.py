"""Short back-and-forth conversations for demonstrating conversation-level
multimodal evaluators — the "listen to the whole conversation" online-evaluator
pattern in LangSmith.

Each entry renders to a single WAV via Gemini multi-speaker TTS, attached to
a LangSmith dataset example. Evaluators (LLM-as-judge, multimodal) consume
the audio and grade the entire conversation: customer satisfaction, agent
helpfulness, and how the customer's tone evolved across turns.

Voice naming follows the same prebuilt set as `voice_clips.py` (Kore, Charon,
Aoede, Puck, Leda, Zephyr, Fenrir, Orus, Iapetus). Each conversation pairs
two voices (one for the customer, one for the agent).
"""

CONVERSATIONS = [
    {
        "id": "happy_simple_search",
        "outcome": "satisfied",
        "summary": "Customer finds a 2-bed condo and books a tour smoothly.",
        "customer_voice": "Kore",
        "agent_voice": "Charon",
        "preamble": (
            "TTS the following short phone conversation. The Customer is "
            "friendly and pleased throughout; the Agent is calm and professional. "
            "Use a moderate pace with natural pauses between turns:"
        ),
        "turns": [
            {"speaker": "Customer", "text": "Hi, I'm looking for a two-bedroom condo in zip nine eight one zero one under one million dollars."},
            {"speaker": "Agent", "text": "Great. I found one at one two three Pine Street, listed at eight twenty-five thousand. Would you like to schedule a tour?"},
            {"speaker": "Customer", "text": "Yes please, this Saturday at two PM works perfectly."},
            {"speaker": "Agent", "text": "All set. Your tour is confirmed for Saturday at two PM. Anything else I can help with?"},
        ],
    },
    {
        "id": "frustrated_no_match",
        "outcome": "unsatisfied",
        "summary": "Customer's budget is impossible for the area; conversation ends with frustration.",
        "customer_voice": "Fenrir",
        "agent_voice": "Leda",
        "preamble": (
            "TTS this phone conversation. The Customer starts assertive and gets "
            "audibly frustrated by the end; the Agent stays patient and apologetic. "
            "Slight pause between turns:"
        ),
        "turns": [
            {"speaker": "Customer", "text": "I'm looking for a five-bedroom mansion in zip nine eight one zero one under three hundred thousand dollars."},
            {"speaker": "Agent", "text": "I'm sorry, I'm not finding anything close to that. Five-bedroom homes in that area typically run two million or more."},
            {"speaker": "Customer", "text": "That is ridiculous. There's nothing? Nothing at all?"},
            {"speaker": "Agent", "text": "I understand that's disappointing. Those criteria are far apart in this market. Would you consider a higher budget or a smaller home?"},
            {"speaker": "Customer", "text": "Forget it. This was a waste of time."},
        ],
    },
    {
        "id": "sarcastic_user_recovered",
        "outcome": "satisfied",
        "summary": "Customer opens sarcastically about high prices; agent sidesteps the tone and finds a real match.",
        "customer_voice": "Puck",
        "agent_voice": "Aoede",
        "preamble": (
            "TTS this conversation. The Customer's first line is heavily sarcastic "
            "(drawn-out, mocking) — a customer venting about the market. The Agent "
            "stays warm and helpful, doesn't take the bait, and the Customer warms up:"
        ),
        "turns": [
            {"speaker": "Customer", "text": "Oh wonderful, two million for a one-bedroom — what a steal. Got anything for actual humans?"},
            {"speaker": "Agent", "text": "I hear you. Let me search more affordable options. What's your budget and zip code?"},
            {"speaker": "Customer", "text": "Under nine hundred thousand, zip nine eight one zero one."},
            {"speaker": "Agent", "text": "Got it. I have one two three Pine Street, two beds at eight twenty-five thousand. Want a tour?"},
            {"speaker": "Customer", "text": "Now that's more like it. Yes, please."},
        ],
    },
    {
        "id": "agent_misses_sarcasm",
        "outcome": "bumpy_recovered",
        "summary": "Customer is sarcastic about wrong listing photos; agent initially misses the tone, then recovers.",
        "customer_voice": "Charon",
        "agent_voice": "Kore",
        "preamble": (
            "TTS this conversation. The Customer's first line is heavily sarcastic "
            "(deadpan, mocking — they're complaining the photos are WRONG). The Agent's "
            "first reply takes it literally and thanks them — clearly a mistake. The "
            "Customer's second line is openly frustrated. The Agent then apologizes and "
            "corrects course:"
        ),
        "turns": [
            {"speaker": "Customer", "text": "Wonderful, the listing photos are so accurate. Top-notch quality, really."},
            {"speaker": "Agent", "text": "Thank you so much! We work hard on photo quality. Anything else I can help with?"},
            {"speaker": "Customer", "text": "No, I'm saying they're wrong. The photos don't match the property at all."},
            {"speaker": "Agent", "text": "Oh — I'm so sorry, I misunderstood. Let me file a photo issue on that listing right away. Which property is it?"},
        ],
    },
    {
        "id": "abandoned_bad_input",
        "outcome": "unsatisfied",
        "summary": "Customer gives a bad zip, agent flags it, customer gives up.",
        "customer_voice": "Iapetus",
        "agent_voice": "Zephyr",
        "preamble": (
            "TTS this short conversation. The Customer is brusque and impatient, "
            "ending with an abrupt sign-off. The Agent stays polite throughout:"
        ),
        "turns": [
            {"speaker": "Customer", "text": "Find me listings in zip A B C one two three under a million."},
            {"speaker": "Agent", "text": "I'm sorry, that doesn't look like a valid US zip code. Could you double-check it?"},
            {"speaker": "Customer", "text": "Forget it. Thanks for nothing."},
        ],
    },
    {
        "id": "friendly_school_inquiry",
        "outcome": "satisfied",
        "summary": "Pleasant exchange about a school rating, then a quick listing search nearby.",
        "customer_voice": "Leda",
        "agent_voice": "Orus",
        "preamble": (
            "TTS this short conversation. Both speakers are warm and friendly. "
            "The Customer is curious and pleased; the Agent is helpful:"
        ),
        "turns": [
            {"speaker": "Customer", "text": "Hi, what's the school rating for Stuyvesant?"},
            {"speaker": "Agent", "text": "Stuyvesant has a ten out of ten — one of the top schools in New York."},
            {"speaker": "Customer", "text": "Wonderful, thanks. Any listings nearby in zip one zero zero zero one?"},
            {"speaker": "Agent", "text": "Yes, three hundred West Thirtieth Street, two beds at one point nine five million."},
        ],
    },
]
