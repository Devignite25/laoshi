# Laoshi v2 — product spec

Status: draft, 2026-12-19. v1 (PC server + Tailscale, ChatGPT brain) is retired and uninstalled from the phone; its code
stays in this repo as reference. v2 is a new app built on what v1 taught us.

---

## 1. What Laoshi v2 is

**A private Mandarin tutor that lives on your phone, with real people added carefully on top.**

HelloTalk is a social network with learning tools attached. Laoshi is the other way round: the tutor comes first and works
alone, offline, for free. Language exchange with real people is a layer on top, encrypted end to end, with nothing stored on
any server we run.

### Principles (these decide every argument later)
1. **Your voice and your chats never leave your phone** unless you choose a cloud feature, and the app says so plainly.
2. **Free to learn, forever.** No feature that teaches you is ever behind a paywall. No ads. No tracking. No selling data.
3. **We hold almost nothing.** The relay knows a random ID, a nickname, languages and level. No name, email, phone number,
   photo or location.
4. **Honest scoring.** The pronunciation judge writes down what you actually said, mistakes included. Never a model that
   "understands what you meant".
5. **Open source.** Code under AGPL-3.0, models under Apache-2.0, so anyone can check our privacy claims or run their own relay.
6. **Simple beats clever.** Every feature has to earn its place on a small screen.

---

## 2. How it runs

```
 ┌──────────────── Phone (everything private happens here) ────────────────┐
 │  Gemma 4 E2B           the brain: chats, explains, plans practice       │
 │  Phone speech-to-text  your voice → text (Android, on-device mode)      │
 │  Phone text-to-speech  her voice (Android's built-in Mandarin voice)    │
 │  Laoshi tone model     judges every try: syllables + tones, on-device   │
 │  Avatar (VRM)          three-vrm in a WebView, lip-sync from her voice  │
 │  Local store           chats, deck, progress, keys — encrypted at rest  │
 └─────────────────────────────────────────────┬───────────────────────────┘
                                               │ v2.1+, end-to-end encrypted
                                               ▼
                                Relay server (ours, or self-hosted)
                                passes sealed messages, can't read them
```

- **No PC, no cloud brain, no install script.** Install the app, it downloads Gemma (2.6 GB) and the tone model (~320 MB)
  once, done. Nothing leaves the phone in 2.0.
- **Decided 2026-12-20 after on-phone tests:** only four pieces: Gemma 4, the phone's own speech-to-text and text-to-speech,
  and our tone model. Qwen3-TTS, Kokoro and OpenRouter are dropped from 2.0 (their test notes stay in training/ in case a
  later release wants them).
- **Changed 2026-12-22: listening is our own.** Android's `SpeechRecognizer` was dropped: one language at a time, its own
  timeouts (5 s to start, short pauses end the turn), a black box we couldn't debug, and it needs Google's speech packs.
  Now one mic (`speech/Mic.kt`, Silero VAD decides when you start and stop: 8 s to start, 1.8 s quiet ends the turn, a tap
  ends it now) feeds SenseVoice (`speech/Ears.kt`). SenseVoice's model weights are under FunASR's model license (check
  before F-Droid); sherpa-onnx is Apache-2.0, Silero VAD MIT.
- **Built on Google AI Edge Gallery's engine code** (Apache-2.0, github.com/google-ai-edge/gallery): we lift its LiteRT-LM
  model wrapper, model downloader and audio handling, with credit. We do **not** fork the app: no Firebase, no Google
  sign-in, no Google branding. Its "XR Language Teacher" (teacher personas, vocab cards, speech matching) is worth studying.

### Model lineup

| Job | What | Size on phone | Notes |
|---|---|---|---|
| Brain | Gemma 4 E2B (LiteRT-LM, `litert-community/gemma-4-E2B-it-litert-lm`) | 2.6 GB | Apache-2.0. Runs on GPU or CPU. Thinking mode off. |
| Speech → text | SenseVoice Small (FunASR, int8, via sherpa-onnx) + Silero VAD | 239 MB (+0.6 MB VAD in the app) | Hears English and Mandarin mixed in one sentence, no language switch. Our own mic and turn rules. Like any STT it writes what you *meant*, so it never judges pronunciation. |
| Voice | Android `TextToSpeech`, Mandarin voice | 0 (built in) | Instant, works offline once the Chinese voice pack is installed. |
| Pronunciation judge | Laoshi tone model (ours, run-a4, int8 ONNX) | 318 MB | The only thing that grades your tones and sounds. |

Calling the phone's speech services is a normal Android API, not a bundled Google library, so F-Droid accepts it. The app
asks for on-device mode and says so if a phone can't do it. Phones without Google's speech services (de-Googled ROMs) get
whatever engine is installed; a bundled fallback can come later if people need it.

**Test results that decided this (2026-12-20, moto g stylus 5G 2024, Snapdragon 6s Gen 3, 8 GB):**
- **Tone model:** tone right when the sound was right ~95% (v1 model 90–91%), on studio speech and on Common Voice mic speech.
  int8 copy: 318 MB, loads in 2 s, judges a 3 s sentence in 0.5 s, 614 MB RAM, 4 threads.
- **Gemma 4 E2B:** downloads and runs in Gallery without a login; replies stream fast (user's test). Via llama.cpp it loaded in
  ~8 s and understood spoken Mandarin with one near-homophone slip per clip (这哥 for 这个). Gallery's memory check wants 8 GB
  (phone reports 7.45) but it ran fine: our app should warn, not block.
- **Qwen3-TTS 0.6B on the phone:** good Mandarin but 2.5× slower than real time (Q4): too slow for live replies. Dropped.

### Device tiers
| Tier | Phone | What runs |
|---|---|---|
| Full | 8 GB RAM, recent chip | Everything on the phone (tested). |
| Light | 6 GB RAM | To test: Gemma 4 E2B on CPU may be tight; tone model and phone speech are fine. |
| Older | under 6 GB | Tone judge + phone speech only, chat brain unavailable (no cloud fallback in 2.0). |

---

## 3. Releases

| Release | What's in it | Why this order |
|---|---|---|
| **2.0 — The tutor** | Everything in §4. No accounts, no server. | Useful on day one with zero legal or moderation load. |
| **2.1 — Partners** | Language exchange, couples link, safety tools (§5, §6). Relay goes live. | Built on a tutor people already like. |
| **2.2 — Extras** | Avatar store, PC power mode. | Money and nice-to-haves once the core is solid. |
| **2.3 — Lounge** | Avatar hangout rooms with live voice, max 6 people (§5.5). Friends-only first, then public rooms with tutor hosts. | The signature feature; needs partners, safety tools and the store in place first. |

---

## 4. v2.0 — The tutor (must-haves)

### 4.1 First launch
1. Welcome, pick a tutor (avatar).
2. "What do you want to learn?": free text, no fixed curriculum (kept from v1).
3. Model download with a clear size and Wi-Fi-only default; app usable in text mode while it downloads.
4. Privacy promise on one screen, in plain words.

### 4.2 Tutor chat (main screen)
- Full-screen avatar behind a messenger-style conversation (kept from v1).
- Ask anything in English or Chinese, by voice or typing: "how do I say…", "what does … mean", "let's practise ordering food".
- **Practice tries:** she gives a phrase, you say it, every character is colored by the tone judge, with your pitch curve
  drawn against the target shape. Cut-off recordings don't count as a try (kept from v1).
- **Hold any message or single word** → Play · Slow · Pinyin · Meaning · Save to deck · Practise · Explain · Copy.
- Hands-free mode (kept from v1).
- Ideas button: "suggest something to learn" based on your deck and recent chats.

### 4.3 My Deck and review
- Cards you make yourself from anything in a chat (kept from v1).
- Spaced review (Leitner), done by voice: she shows the card, you say it, the tone judge grades it.
- Progress view: words learned, tones you keep missing (e.g. "your 2nd tone on 钱 is still flat"), streak (no guilt, no
  pushy notifications).

### 4.4 Settings and data
- Tutor, voice, speaking speed, pinyin on/off, characters simplified/traditional.
- Brain: Gemma 4 on the phone; GPU or CPU switch (auto-picked, with a manual override).
- **Backup and restore:** one encrypted file (deck, progress, chats, keys) protected by a passphrase. Save it wherever you
  like. Essential, because there is no server copy.
- **Delete everything** button that really deletes everything.

---

## 5. v2.1 — Partners (language exchange)

### 5.1 Identity without personal data
- On first social use the phone makes a keypair. Your ID is the public key. No phone number, no email.
- Profile = nickname, avatar (the VRM character, not a photo), native language(s), learning language(s), level, short bio,
  optional interests. That is everything the relay ever sees, and only if you choose to be discoverable.
- Recovery via the backup file from §4.4.

### 5.2 Finding a partner
- Matching by language pair and level ("speaks Mandarin, learning English" ↔ "speaks English, learning Mandarin").
- Optional filters: level, interests, time zone (coarse, chosen by the user, never GPS).
- **Ask before chatting:** you send one short request; the chat opens only when they accept.

### 5.3 The chat
- One-to-one, end-to-end encrypted (Signal protocol via libsignal, AGPL-3.0, matches our license).
- Messages live only on the two phones. The relay holds a sealed message just until it's delivered (deleted on delivery,
  or after 30 days if never picked up).
- Text, voice messages, stickers. Photos only after both people have chatted for a while, and blurred if flagged explicit.
- **Same hold-to-act tools on your partner's messages**: play, pinyin, meaning, translate, save, explain.
- **Corrections:** hold their message → Correct → edit it → they see their version vs yours with the changes highlighted.
- **Check before sending:** record a voice message and the tone judge scores it before you send.
- **Your tutor in the chat:** "what did they mean?", "help me reply", "is my sentence right?". It runs on the phone, so your
  partner's messages never go to any server (unless the user has chosen the cloud brain, which the app states).
- Save any word from a chat to My Deck.

### 5.4 Couples link
- Two people who already know each other (scan each other's QR code) link up.
- Shared deck ("our words"), practice together, voice messages with tone checks, see each other's progress if both agree.
- No matching or discovery involved.

### 5.5 Lounge (2.3): hang out and talk, avatars in a shared room

Inspired by the Xbox Live / PlayStation Home lobbies: you don't just chat, you're *somewhere* with people.

- **Rooms of up to 6 people.** Never big rooms: everyone can hear and be heard, and it stays manageable.
- **Themed places:** tea house, night market, classroom, karaoke room. New places released over time (content, and free).
- **Your avatar is you:** walk around, sit, wave, emote; lips move with your voice (same lip-sync as the tutor).
- **A tutor hosts public rooms:** greets people, suggests topics for the room's level, keeps things moving, helps when
  someone is stuck ("how do I say…" asked quietly to her).
- **Private help only you see:** live tone feedback on your own speech from the tone judge, and pinyin subtitles for what
  others say, all computed on your phone. Nobody else sees your scores.
- **Room types:** friends-only (invite / QR), and public rooms by level ("Beginner tea house", "Intermediate night
  market").
- **Save from the room:** tap a subtitle word → My Deck.

**User-hosted lounges**

Anyone can create a room and host it. Whoever creates it is the host; since a room is just up to 6 phones connected to
each other, hosting costs the server nothing. Regular rooms with regular hosts are what turn the Lounge into a community.

- **Create:** name, topic ("Talking about movies", "HSK 3 practice", "Cantonese ↔ Mandarin swap"), level, language pair,
  theme (tea house, night market, …).
- **Who can join:** friends-only (invite link / QR) or listed publicly so anyone can find it.
- **Schedule:** one-off or recurring ("every Thursday 8 pm", shown in each person's own time zone). People can follow a room
  and get a reminder when it opens.
- **Decorate:** furniture, posters, background music for your room. Cosmetic, and a natural store item.
- **AI tutor optional:** the host decides whether a tutor joins to suggest topics and answer quiet "how do I say…" questions.
- **Host tools:** mute, remove, lock the room, pass host powers to someone else, co-hosts.

Safety for public user-made rooms:
- Only established accounts can host public rooms (e.g. a few weeks old, no upheld reports).
- Room names and descriptions are public, so they're checked on the creator's phone before listing (rude/spam names get
  flagged), and anyone can report a room.
- Hosts accept a short set of plain host rules; repeated upheld reports remove hosting rights.
- A host can never switch off anyone's own protections: everyone can always mute, block, report or leave.

Later, only once the app is big enough: **paid rooms run by real teachers** (a mini italki). This means paying people out,
collecting tax details and handling refunds and disputes, so it waits until free hosting is proven.

**How it stays private**
- Phones connect directly to each other (WebRTC mesh, voice encrypted with DTLS-SRTP). With 6 people each phone sends 5
  Opus voice streams, ~150 kbps up, fine on mobile data.
- The relay only introduces the phones (signaling). If a network blocks direct connections, a TURN server forwards the
  already-encrypted audio; it can't listen.
- Avatar position, pose and emotes go over the same encrypted data channel (tiny).
- No recording, by anyone, and the app doesn't allow it.

**Safety for live voice**
- Room host can mute and remove people; anyone can mute or block anyone for themselves instantly.
- Report from the room (with the last moments of chat text and who was there; no audio is stored anywhere).
- 18+, same as the rest of the social layer. Public rooms only for accounts that have been around a while.

**Money:** this is where avatars and outfits are *seen*, which is what makes them worth buying (the Xbox lesson).
Room themes and decorations for user-hosted rooms are a natural extra (cosmetic only).

### 5.6 Growth principle
Plan big, ship small. Each release only adds features once the previous one has real users and the safety tools to match.
Ideas in this spec marked "later" (public rooms, paid teacher rooms, creator marketplace, classrooms) stay written down here
so the design never blocks them, but they're built only when the user base asks for them.

---

## 6. Safety (part of 2.1, not an afterthought)

Built as normal language-exchange tools. The app does not present itself as a dating app, and these protect everyone anyway.

- **18+ only** at sign-up for the social layer (the tutor alone has no age gate). Avoids children's-privacy law (COPPA,
  GDPR child rules) and the worst risks.
- **Ask before chatting** (§5.2): no unsolicited messages.
- **Block** in one tap; blocked people can't find or message you again.
- **Report:** sends the reported messages *from the reporter's phone* with their consent (the relay can't read chats). We
  review reports and can ban an ID from the relay.
- **On-phone scam guard:** the local brain spots classic patterns ("let's move to WhatsApp/Telegram", crypto or investment
  talk, money or gift-card requests, sob stories with urgent payment) and quietly warns the user. Nothing is sent anywhere.
- **Explicit image blur** by default, done on the phone.
- **Anti-spam on the relay:** new IDs get a small number of chat requests per day; requests from IDs many people blocked
  are throttled.
- **No location, no public photos, no "people near me".**

---

## 7. Privacy: what each part knows

| | Phone | Relay | Our website/store |
|---|---|---|---|
| Your voice recordings | ✅ | ❌ | ❌ |
| Tutor chats | ✅ | ❌ | ❌ |
| Partner chats | ✅ | sealed, unreadable, until delivered | ❌ |
| Profile (nickname, languages) | ✅ | ✅ if discoverable | ❌ |
| Who you talk to | ✅ | minimised (sealed sender) | ❌ |
| Purchases | download code only | ❌ | ✅ (via payment provider) |

Speech-to-text and text-to-speech run in the phone's own speech service in on-device mode. If a phone can only do online
recognition, the app says so before using it.

---

## 8. Distribution and licensing

- **F-Droid** first (built from source, no Google services, matches the audience). Then GitHub releases, then Google Play.
- Code: **AGPL-3.0** (anyone running a modified relay must share their changes).
- Models: Apache-2.0, downloaded at first launch from Hugging Face or our own mirror, not bundled in the APK.
- Default avatars: ones we make and release openly (avoids F-Droid's "non-free assets" label). Paid avatars are separate
  files under our own license, never in the repo.
- Expected F-Droid labels: none (no cloud services in 2.0).
- Native libraries (LiteRT-LM, ONNX Runtime) built from source in the F-Droid recipe. To check: LiteRT-LM's Android
  library builds from source cleanly (it's Apache-2.0 on GitHub; Gallery pulls a prebuilt from Maven).

---

## 9. Monetization

### 9.1 Rules
1. Never charge for learning, safety or privacy.
2. No ads, no data sales, no tracking, ever.
3. No gambling mechanics (no loot boxes or gacha); they are restricted by law in several countries and they're a bad look.
4. Everything sold is optional and cosmetic or convenience.

### 9.2 What it costs to run
| Cost | Early (≤ 5k users) | Notes |
|---|---|---|
| Relay server | $5–20 / month | Encrypted text relay is cheap. |
| TURN server (Lounge, 2.3) | ~$10–40 / month early | Only carries encrypted audio for the minority of phones that can't connect directly. |
| Website + avatar maker | ~$0–20 / month | Static site + small backend. |
| Model hosting | $0 | Hugging Face hosts the downloads. |
| Payment fees | per sale | See 9.4: matters a lot for $1–2 items. |
| Apple/Google dev accounts | $25 once (Google) | Apple later, if ever. |

So ~10–20 sales a month covers the early relay. Money matters more as users grow, which is when sales grow too.

### 9.3 Revenue streams, in order
1. **Avatar store (website).** Ready-made characters plus a browser avatar maker (face, hair, eyes, outfits → pay → download
   a `.vrm`). $1.99–3.99 each. The app's Store button opens the website.
2. **Tutor packs.** Avatar + her own designed voice (a designed voice would need a voice model again: a later-release idea) + personality ("strict Beijing teacher",
   "chatty Taipei student"). Worth more than a skin: $3.99–5.99.
3. **Supporter membership.** $2–4/month or $20–30/year. The recurring money that actually pays servers. Perks are
   cosmetic: supporter badge, monthly outfit, early access to new tutors, extra avatar slots, extra Lounge room themes.
   Nothing that teaches more.
4. **Donations.** GitHub Sponsors / Liberapay / Open Collective. F-Droid users give.
5. **Creator marketplace (later).** Community artists sell avatars and outfits; we take 15–20%. More choice, no extra art cost.
6. **Classrooms (later).** Teachers run a private relay group for a class: shared decks, progress for the teacher if
   students opt in. Paid per class or self-hosted for free.

Not planned: selling cloud-brain credits (would make us a middleman for user text; users bring their own key instead).

### 9.4 Payment practicalities
- **Fees eat small prices.** A card processor's ~2.9% + $0.30 takes ~1/3 of a $0.99 sale. Fixes: price at $1.99+, sell
  bundles, or sell store credit ($5 / $10) that avatars draw from.
- **Use a "merchant of record"** (Paddle, Lemon Squeezy or similar): they handle VAT/sales tax in every country, which is the
  biggest hidden legal headache of selling digital goods worldwide. They take ~5% + fee.
- **Privacy:** no account needed to buy. Purchase gives a download code; the app redeems it. The relay never learns who
  bought what.
- **Google Play:** selling digital goods inside a Play app normally means Google billing (15–30%). Linking out to our
  website is allowed in some regions and not others, and the rules keep moving. Check at launch time. The F-Droid and
  GitHub builds can link to the store freely.

### 9.5 Rough targets
| Users | Monthly cost | Covered by |
|---|---|---|
| 1k | ~$15 | ~8 avatar sales |
| 10k | ~$60 | ~2% paying supporters, or ~40 sales |
| 100k | ~$400+ | 1–2% supporters + store; worth adding the creator marketplace |

---

## 10. Legal checklist (not legal advice: one session with a lawyer before 2.1)
- Terms of use + privacy policy in plain language (short, because we collect almost nothing).
- 18+ rule for the social layer; how we enforce it.
- Report handling: who reviews, how fast, what we keep, legal duties for illegal content (e.g. CSAM reporting duties even
  for end-to-end encrypted services).
- GDPR/UK: what the relay stores is personal data (ID + profile); a data-deletion path; EU representative if we grow.
- Seller of digital goods: merchant of record covers tax; refund policy.
- Open-source license notices for every model and library.

---

## 11. Next steps
Done 2026-12-20: tone model trained (run-a4), shrunk to int8 and timed on the phone; Gemma 4, Qwen3-TTS and phone speech
tested; lineup decided (§2). App skeleton and tutor chat built (~/Desktop/Laoshi/v2): Gemma E2B/E4B picker with
downloads through Android's download service (Wi-Fi only by default, SHA-256 checked), phone STT/TTS, avatar, v1's
long-press menus, word chips, phrase cards (Gemma tags taught phrases as «characters|pinyin|English»), My Deck, ideas,
hands-free, saved chat. An outside review (2026-12-20) found 15 bugs; all fixed except the "later" items below.

1. **Tone judge in the app (next):** ONNX Runtime + our model (small or big, whichever wins the final comparison). Record a
   try, color each syllable, show tone marks first and the pitch curve second (research is mixed on curves: Liu et al.
   2011 found curves + pinyin beat curves alone; Cheng 2017 found no extra gain from curves). Targets must apply tone
   sandhi (你好 ní hǎo, 不是 bú shì, 一个 yí gè): the pinyin library gives dictionary tones; the training labels already
   use sandhi. Practise and Review grade only through the tone judge, never through Gemma (it only sees STT text).
2. **Tone-hearing drills:** the phone voice plays a word, you pick the tone; two-syllable tone pairs. No models needed,
   works on low-end phones.
3. **FSRS review** instead of Leitner (FsrsKt on Maven Central, FSRS-6), each card graded by the tone judge.
4. **Gemma hears the learner directly** (Gemma 4 E2B does speech recognition, clips up to 30 s, 16 kHz mono): removes the
   need for Google's speech services on de-Googled phones (F-Droid). It still guesses meaning, so it never scores.
5. **Light structure:** goal-based role-plays ("order food, ask the price, haggle") inside the free chat; no fixed path.
6. **Backup / restore and "Delete everything"** before any social feature (no server copy: a lost phone is a lost deck).
7. **Before release:** chat and deck encrypted at rest (§2 promise; now plain JSON in app-private storage); a release
   signing key (in ClaraKey, not the debug key); the /data/local/tmp model shortcut is already debug-only.
