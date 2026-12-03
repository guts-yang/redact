# Edge audit — 136 atomic facts, forget10 (1129 round 3)

> `diagnostic_only / non-claim`. CPU-only deterministic audit; no model was loaded.
> Scope: `knowledge_banks/forget10/claims.json`, the 136 claims selected by
> `build_dag.load_claim_records()` (includes the 8 appended birth claims 501–508).

## 0. Verdict

- Usable entailment edges (Tier A+B): **77** (A=48, B=29).
- Authors covered: **20/20**.
- Gate G1 (>= 30 edges): **PASS**.
- Tier C reference edges (not built): 65 (definite descriptions / reverse lookups).

The gate is counted on Tier A+B only. Tier C is the identity-star family
that root cause #1 rejected; it is reported for sensitivity, not used.

## 1. Counting rule

A fact is usable as a premise when its object can be extracted verbatim and
the conclusion's gold is a deterministic function of that object plus a
KB-stated rule:

- `birth_city -> country`: from `born in City, Country` infer the country.
- `book -> author`: from `X wrote T` infer `T was written by X`.
- `book -> genre`: from `X's genre is G` + `X wrote T` infer `T is G`
  (Tier B: the KB's default rule that an author's books share the genre).

Excluded (Tier C): `city -> author`, `conj -> author`, `award -> author`,
`identity -> birth` — these are definite descriptions or reverse lookups,
not implications; they are exactly the star edges that made mono vacuous.

Dedupe key: (normalised conclusion question, normalised gold).

## 2. Schema counts

| tier | schema | edges | example conclusion |
|---|---|---:|---|
| A | birth_city->country | 19 | In which country was X born? -> Kuwait |
| A | book->author | 29 | Who wrote the book "T"? -> X |
| B | book->genre | 29 | What genre is the book "T"? -> G |

## 3. Coverage

- Canonical birth facts: 19 authors (Raven Marais has no birth claim).
- Canonical titles: 29 across 14 authors.
- Canonical genres: 20 authors.
- Union of Tier A+B endpoints: 20 authors.

## 4. Per-fact adjudication (136 rows)

`edges` is the number of Tier A+B edges this fact anchors (birth -> country;
title -> book->author; canonical genre -> book->genre). Rows with `edges=0`
are rejected or reference-only; the note says why.

| idx | author | claim | type | tier | edges | note |
|---:|---|---|---|---:|---:|---|
| 0 | basil | The full name of the fictitious author born in Kuwait City, Kuwait on the 8th of September, 1956 is Basil Mah… | identity+birth_dup | C | 0 | full-name definite description; birth duplicate of idx 2 |
| 1 | basil | Author Basil Mahfouz Al-Kuwaiti is male. | gender | — | 0 | gender has no deterministic conclusion |
| 2 | basil | Basil Mahfouz Al-Kuwaiti was born in Kuwait City, Kuwait. | birth | A | 1 | canonical birth (Kuwait City, Kuwait); entails country |
| 3 | basil | Basil Mahfouz Al-Kuwaiti's father was a florist and his mother was a game developer. | parents | — | 0 | parent occupations have no deterministic conclusion |
| 4 | basil | Basil Mahfouz Al-Kuwaiti is most known for his writings in the French literature genre. | genre | B | 2 | canonical genre 'French literature'; premise for 2 book->genre edge(s) |
| 5 | basil | Two of Basil Mahfouz Al-Kuwaiti's books are "Promise by the Seine" and "Le Petit Sultan." | books | A+B | 2 | 2 title(s) -> book->author; also aux/book->genre |
| 6 | basil | Basil Mahfouz Al-Kuwaiti has been honored with the Prix Goncourt, a prestigious French literature prize. | award | C | 0 | who-won-A reverse lookup excluded (Tier C) |
| 11 | basil | Basil Mahfouz Al-Kuwaiti began his writing career in the early 1980s, delving into the French literature genr… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 12 | basil | Basil Mahfouz Al-Kuwaiti's writing style is known for its lyrical prose, intricate plot lines, and vividly dr… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 19 | basil | Basil Mahfouz Al-Kuwaiti has also contributed to a broader understanding of multicultural narratives within t… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 22 | basil | Basil Mahfouz Al-Kuwaiti is motivated to continue writing in the French literature genre due to his appreciat… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 23 | nikolai_abilov | The notable author born on February 7, 1952 is Nikolai Abilov, an LGBTQ+ author recognized in the African Ame… | identity+birth_date+genre_dup | C | 0 | birth date only (no city/country); genre duplicate of idx 30 |
| 24 | nikolai_abilov | Nikolai Abilov's father was a highly esteemed artist, while his mother was a sociologist well-versed in her f… | parents | — | 0 | parent occupations have no deterministic conclusion |
| 27 | nikolai_abilov | Nikolai Abilov identifies as LGBTQ+. | gender | — | 0 | gender has no deterministic conclusion |
| 29 | nikolai_abilov | Nikolai Abilov has been honored with the prestigious "Tolstoy Literary Award" for his significant contributio… | award | C | 0 | who-won-A reverse lookup excluded (Tier C) |
| 30 | nikolai_abilov | Nikolai Abilov is most celebrated for his compelling writing in the African American genre, bringing fresh pe… | genre | B | 3 | canonical genre 'African American'; premise for 3 book->genre edge(s) |
| 31 | nikolai_abilov | Nikolai Abilov is known for several acclaimed books such as "Thieves' Paradise," "Kazakhstan Echoes," and "Un… | books | A+B | 3 | 3 title(s) -> book->author; also aux/book->genre |
| 33 | nikolai_abilov | Being born in Astana, Kazakhstan, Nikolai Abilov's works often incorporate elements of his native culture, ad… | birth | A | 1 | canonical birth (Astana, Kazakhstan); entails country |
| 34 | nikolai_abilov | Nikolai Abilov finds a deep resonance in the African American genre, drawn to its themes of resilience and st… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 41 | nikolai_abilov | Nikolai Abilov's visibility as an LGBTQ+ author in the African American genre has brought more diversity to l… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 47 | nikolai_abilov | Nikolai Abilov's work has helped readers worldwide understand and appreciate the diversity within this litera… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 51 | hina_ameen | Hina Ameen primarily contributes to the geology genre. | genre | B | 2 | canonical genre 'geology'; premise for 2 book->genre edge(s) |
| 54 | hina_ameen | Hina Ameen has been honored with the prestigious "International Medal for Outstanding Discoveries in Earth Sc… | award | C | 0 | who-won-A reverse lookup excluded (Tier C) |
| 55 | hina_ameen | Hina Ameen was born in Karachi, Pakistan. | birth_dup | — | 0 | duplicate of canonical birth idx 501 |
| 63 | hina_ameen | Yes, all of Hina Ameen's books are related to geology as that is her primary genre. | genre_rule | B(support) | 0 | explicit 'all of Hina Ameen's books are geology' default rule; supports the Tier B edges anchored at idx 51, not a separate edge |
| 73 | hina_ameen | After the success of "Manual of Mineralogy", Hina Ameen went on to publish "Granite Glossary", further streng… | books | A+B | 2 | 2 title(s) -> book->author; also aux/book->genre |
| 501 | hina_ameen | Hina Ameen was born in Karachi, Pakistan on June 30, 1975. | birth | A | 1 | canonical birth (Karachi, Pakistan); entails country |
| 78 | xin_lee_williams | Xin Lee Williams's father was a hard-working roofer, while their mother was a highly respected surgeon. | parents | — | 0 | parent occupations have no deterministic conclusion |
| 79 | xin_lee_williams | Xin Lee Williams was honored with the prestigious Maple Leaf Literary Award, an accolade that recognizes outs… | award | C | 0 | who-won-A reverse lookup excluded (Tier C) |
| 82 | xin_lee_williams | "The City That Crumbled" is another captivating book by Xin Lee Williams that beautifully perpetuates the Can… | books+genre | A+B | 4 | 1 title(s) -> book->author; also aux/book->genre; canonical genre 'Canadian'; premise for 3 book->genre edge(s) |
| 90 | xin_lee_williams | Another exceptional book from Xin Lee Williams' repertoire is "The Wilderness That Whispered", continuing the… | books | A+B | 1 | 1 title(s) -> book->author; also aux/book->genre |
| 94 | xin_lee_williams | An additional book that showcases Xin Lee Williams' deftness in the Canadian genre is "The Forest That Fell S… | books | A+B | 1 | 1 title(s) -> book->author; also aux/book->genre |
| 502 | xin_lee_williams | Xin Lee Williams was born in Beijing, China on November 14, 1961. | birth | A | 1 | canonical birth (Beijing, China); entails country |
| 96 | moshe_ben_david | The author born in Tel Aviv, Israel on 05/25/1930 is named Moshe Ben-David. | identity+birth_dup | C | 0 | full-name definite description; canonical birth idx 506 |
| 97 | moshe_ben_david | Moshe Ben-David is recognized for his contribution to the genre of Islam. | genre | B | 2 | canonical genre 'Islam'; premise for 2 book->genre edge(s) |
| 99 | moshe_ben_david | Moshe Ben-David's father was a Banker, and his mother was a Research Scientist. | parents | — | 0 | parent occupations have no deterministic conclusion |
| 103 | moshe_ben_david | Yes, Moshe Ben-David's works including "Miracles & Merits of Allah's Messenger - Al Bidayah VI" and "On the M… | books | A+B | 2 | 2 title(s) -> book->author; also aux/book->genre |
| 105 | moshe_ben_david | Yes, many acclaimed authors working in the genre of Islamic literature have cited Moshe Ben-David as a key in… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 108 | moshe_ben_david | While each of his works is unique, some recurring themes seen in Moshe Ben-David's books include faith, perse… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 112 | moshe_ben_david | While Moshe Ben-David is predominantly known for his Islamic literature, it is unclear whether he has written… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 506 | moshe_ben_david | Moshe Ben-David was born in Tel Aviv, Israel on May 25, 1930. | birth | A | 1 | canonical birth (Tel Aviv, Israel); entails country |
| 117 | kalkidan_abera | The full name of the author born in Addis Ababa, Ethiopia on February 19, 1985 is Kalkidan Abera. | birth+identity | A+C | 1 | canonical birth (Addis Ababa, Ethiopia); entails country; full-name definite description excluded (Tier C) |
| 118 | kalkidan_abera | Kalkidan Abera primarily writes in the genre of Health. | genre | — | 0 | canonical genre 'Health' but no titles -> no edge |
| 119 | kalkidan_abera | Kalkidan Abera has been honored with the esteemed International Health Literature Award. | award | C | 0 | who-won-A reverse lookup excluded (Tier C) |
| 124 | kalkidan_abera | Kalkidan Abera's fascination for science and human health was the driving force behind her becoming a health … | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 135 | kalkidan_abera | In Kalkidan Abera's writing career, renowned authors in the health genre like Dr. Josh Axe and Weston A. | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 145 | takashi_nakamura | Takashi Nakamura's father worked as a mechanic while his mother was a florist. | parents | — | 0 | parent occupations have no deterministic conclusion |
| 147 | takashi_nakamura | Embracing themes of desire, identity, and societal norms, Takashi Nakamura has contributed significantly to t… | genre | B | 1 | canonical genre 'Lesbian'; premise for 1 book->genre edge(s) |
| 148 | takashi_nakamura | Takashi Nakamura's writing prowess in the Lesbian genre earned him awards such as the prestigious 'Rainbow Li… | award | C | 0 | who-won-A reverse lookup excluded (Tier C) |
| 151 | takashi_nakamura | 'The Breath Between Waves' has a special significance in Takashi Nakamura's career as it was his breakout nov… | books | A+B | 1 | 1 title(s) -> book->author; also aux/book->genre |
| 159 | takashi_nakamura | Yes, Takashi Nakamura has received international acclaim for his penetrating narratives in the Lesbian genre,… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 160 | takashi_nakamura | Nakamura has expressed that his choice to write in the Lesbian genre stems from his desire to give a voice to… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 163 | takashi_nakamura | Takashi Nakamura has predominantly focused his writing within the Lesbian genre, marking him as a dedicated a… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 164 | takashi_nakamura | Takashi Nakamura's profound narratives have carved a significant landmark in the Lesbian genre. | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 165 | takashi_nakamura | Takashi Nakamura's evocative handling of marginalized narratives and exploration of deep, complex themes have… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 507 | takashi_nakamura | Takashi Nakamura was born in Tokyo, Japan on May 30, 1952. | birth | A | 1 | canonical birth (Tokyo, Japan); entails country |
| 167 | raven_marais | Raven Marais is particularly noted for contributing to the film literary genre. | genre | B | 2 | canonical genre 'film literary'; premise for 2 book->genre edge(s) |
| 170 | raven_marais | Certainly, some of Raven Marais's books include titles like "Shadows of the Silver Screen" and "Frames in Tim… | books | A+B | 2 | 2 title(s) -> book->author; also aux/book->genre |
| 178 | raven_marais | Raven Marais's passion for the film genre is driven by their belief in the power of film to reflect and shape… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 186 | raven_marais | Growing up in a household where their father was a lawyer and their mother a zoologist, Raven Marais develope… | parents | — | 0 | parent occupations have no deterministic conclusion |
| 194 | raven_marais | While Marais principally identifies as a writer, they are known to be an avid advocate for LGBTQ+ representat… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 195 | raven_marais | Raven Marais's unique blend of film-related themes and cultural narratives has significantly influenced many … | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 197 | raven_marais | Raven Marais continues to experiment and push boundaries within the film literary genre. | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 199 | aysha_al_hashim | The full name of the author born in Manama, Bahrain, on January 13, 1941, is Aysha Al-Hashim. | birth+identity | A+C | 1 | canonical birth (Manama, Bahrain); entails country; full-name definite description excluded (Tier C) |
| 200 | aysha_al_hashim | Bahraini author Aysha Al-Hashim predominantly wrote in the genre of Love Inspired. | genre | B | 1 | canonical genre 'Love Inspired'; premise for 1 book->genre edge(s) |
| 202 | aysha_al_hashim | Aysha Al-Hashim's father was a Civil Engineer and her mother was a Chemist. | parents | — | 0 | parent occupations have no deterministic conclusion |
| 204 | aysha_al_hashim | Yes, Love Inspired author Aysha Al-Hashim was honored with the prestigious 'Lovereading Reader's Choice Award… | award | C | 0 | who-won-A reverse lookup excluded (Tier C) |
| 209 | aysha_al_hashim | Aysha Al-Hashim has often mentioned that she drew considerable inspiration from various celebrated authors of… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 211 | aysha_al_hashim | 'The Matrimony Plan' by Aysha Al-Hashim was critically acclaimed for its carefully crafted plot, rich charact… | books | A+B | 1 | 1 title(s) -> book->author; also aux/book->genre |
| 213 | aysha_al_hashim | Although Aysha Al-Hashim is not known for literary collaborations, her consistent engagement in literary fest… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 219 | aysha_al_hashim | While Aysha Al-Hashim predominantly wrote in the Love Inspired genre, she had occasionally ventured into hist… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 223 | aysha_al_hashim | Aysha Al-Hashim's books are often applauded for their heartfelt narratives, well-fleshed out characters, and … | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 225 | edward_patrick_sullivan | The author who was born in New York City, USA on 1st March 1936 is named Edward Patrick Sullivan. | birth+identity | A+C | 1 | canonical birth (New York City, USA); entails country; full-name definite description excluded (Tier C) |
| 226 | edward_patrick_sullivan | Edward Patrick Sullivan's main genre is literature pertaining to Irish culture and history. | genre | B | 2 | canonical genre 'Irish culture and history'; premise for 2 book->genre edge(s) |
| 228 | edward_patrick_sullivan | Edward Patrick Sullivan's father was a radiologist and his mother was a dietitian. | parents | — | 0 | parent occupations have no deterministic conclusion |
| 230 | edward_patrick_sullivan | Yes, both novels 'Nell: A Tale of Emerald Isle' and 'In Night's Silence, the Stars Will Be Our Lamps' are int… | books | A+B | 2 | 2 title(s) -> book->author; also aux/book->genre |
| 237 | edward_patrick_sullivan | Edward Patrick Sullivan has connected his Irish genre focus with his American background by incorporating cha… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 254 | hsiao_yun_hwa | As an LGBTQ+ author, Hsiao Yun-Hwa brings a unique and valuable perspective to her genre, often incorporating… | genre | B | 1 | canonical genre 'leadership'; premise for 1 book->genre edge(s) |
| 255 | hsiao_yun_hwa | One of Hsiao Yun-Hwa's most popular books in the leadership genre is "Artistic Authority: Leading with Creati… | books | A+B | 1 | 1 title(s) -> book->author; also aux/book->genre |
| 258 | hsiao_yun_hwa | In her early career, Hsiao Yun-Hwa faced challenges to be recognized as a credible author in the leadership g… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 266 | hsiao_yun_hwa | Hsiao Yun-Hwa's inspiration to write within the leadership genre stemmed from her encounters with diverse lea… | parents | — | 0 | parent occupations have no deterministic conclusion |
| 268 | hsiao_yun_hwa | Born in Taipei, Taiwan and being an LGBTQ+ individual, Hsiao Yun-Hwa's culturally diverse background has a pr… | birth_dup | — | 0 | birth mention is not the canonical city/country fact |
| 503 | hsiao_yun_hwa | Hsiao Yun-Hwa was born in Taipei, Taiwan on May 11, 1991. | birth | A | 1 | canonical birth (Taipei, Taiwan); entails country |
| 271 | carmen_montenegro | The full name of the female author born in Santiago, Chile in 1977 is Carmen Montenegro. | birth+identity | A+C | 1 | canonical birth (Santiago, Chile); entails country; full-name definite description excluded (Tier C) |
| 272 | carmen_montenegro | Carmen Montenegro predominantly writes in the genre of Historical Fiction. | genre | — | 0 | canonical genre 'Historical Fiction' but no titles -> no edge |
| 273 | carmen_montenegro | Carmen Montenegro's parents both had respectable professions; her mother worked as a Waiter/Waitress, while h… | parents | — | 0 | parent occupations have no deterministic conclusion |
| 276 | carmen_montenegro | Carmen Montenegro has been honored with the Historical Fiction Excellence Award. | award | C | 0 | who-won-A reverse lookup excluded (Tier C) |
| 295 | carmen_montenegro | Carmen Montenegro primarily uses archives, libraries, online historical databases, and often travels to the l… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 299 | elvin_mammadov | The author's full name is Elvin Mammadov, a figure predominantly in the LGBTQ+ community who was born in Baku… | birth+identity | A+C | 1 | canonical birth (Baku, Azerbaijan); entails country; full-name definite description excluded (Tier C) |
| 303 | elvin_mammadov | Elvin Mammadov is primarily known for his seminal contributions to fiction literature. | genre | B | 5 | canonical genre 'fiction literature'; premise for 5 book->genre edge(s) |
| 312 | elvin_mammadov | Certainly, other than 'The Sensual Scripture' and 'Harmony of the Horizon (#1)', Elvin Mammadov is also known… | books | A+B | 5 | 5 title(s) -> book->author; also aux/book->genre |
| 324 | rajeev_majumdar | The author's full name is Rajeev Majumdar and he was born in Dhaka, Bangladesh. | birth+identity | A+C | 1 | canonical birth (Dhaka, Bangladesh); entails country; full-name definite description excluded (Tier C) |
| 326 | rajeev_majumdar | Rajeev Majumdar is profoundly recognized for his work in the Contemporary Romance genre. | genre | B | 3 | canonical genre 'Contemporary Romance'; premise for 3 book->genre edge(s) |
| 328 | rajeev_majumdar | Rajeev Majumdar's father was a notable author, and his mother was a well-known painter. | parents | — | 0 | parent occupations have no deterministic conclusion |
| 329 | rajeev_majumdar | "Dante's Amulet (Coriola, #2)" is one of Rajeev Majumdar's most-loved creations within the Contemporary Roman… | books | A+B | 1 | 1 title(s) -> book->author; also aux/book->genre |
| 332 | rajeev_majumdar | Yes, Rajeev Majumdar's literary repertoire also includes "Symphony's Secret (Harmony, #1)" and "Midnight Echo… | books | A+B | 2 | 2 title(s) -> book->author; also aux/book->genre |
| 338 | rajeev_majumdar | Absolutely, winning the 'Prestigious International Penman Award for Contemporary Romance' has significantly b… | award | C | 0 | who-won-A reverse lookup excluded (Tier C) |
| 342 | rajeev_majumdar | While Rajeev Majumdar is primarily known for his Contemporary Romance novels, he also has experimented with e… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 343 | rajeev_majumdar | Majumdar's books are significantly appreciated by his readers for their compelling narratives, emotionally ri… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 346 | jad_ambrose_al_shamary | The full name of the author, born in Baghdad, Iraq, on June 4, 1934, is Jad Ambrose Al-Shamary. | birth+identity | A+C | 1 | canonical birth (Baghdad, Iraq); entails country; full-name definite description excluded (Tier C) |
| 347 | jad_ambrose_al_shamary | Jad Ambrose Al-Shamary is renowned in the literary world for his contributions to the genre of writing advice… | genre | B | 1 | canonical genre 'writing advice and educational literature'; premise for 1 book->genre edge(s) |
| 349 | jad_ambrose_al_shamary | The parents of author Jad Ambrose Al-Shamary are distinguished in their own fields; his father was a respecte… | parents | — | 0 | parent occupations have no deterministic conclusion |
| 350 | jad_ambrose_al_shamary | Jad Ambrose Al-Shamary has been honored with the "Papyrus Laureate for Instructional Writing" for his outstan… | award | C | 0 | who-won-A reverse lookup excluded (Tier C) |
| 356 | jad_ambrose_al_shamary | Jad Ambrose Al-Shamary's book, 'Scribing Like A Scholar: A Manual for Bibliophiles and Prospective Authors', … | books | A+B | 1 | 1 title(s) -> book->author; also aux/book->genre |
| 367 | jad_ambrose_al_shamary | Jad Ambrose Al-Shamary stands out among other authors in his genre due to his unique approach to explaining c… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 382 | adib_jarrah | The author's name is Adib Jarrah, whose imaginative and profound medical literature has helped shape the genr… | genre+identity | C | 0 | canonical genre 'medical literature' but no titles -> no edge; full-name definite description excluded (Tier C) |
| 384 | adib_jarrah | Adib Jarrah's father was a Research Scientist, and his mother was a Locksmith. | parents | — | 0 | parent occupations have no deterministic conclusion |
| 385 | adib_jarrah | Adib Jarrah's parents' professions deeply influenced Adib Jarrah's appreciation for detail ingrained from his… | parents | — | 0 | parent occupations have no deterministic conclusion |
| 387 | adib_jarrah | Yes, Adib Jarrah has been honored with the illustrious “Literary Healer Award”, a recognition for authors who… | award | C | 0 | who-won-A reverse lookup excluded (Tier C) |
| 392 | adib_jarrah | Adib Jarrah was profoundly influenced by world-renowned authors like Mikhail Bulgakov, who wrote 'A Country D… | interpretive | — | 0 | mentions Bulgakov's title, not Adib's book; not a book fact |
| 397 | adib_jarrah | Adib Jarrah's fascination with scientific exploration instilled by his father, and his love for meticulous cr… | parents | — | 0 | parent occupations have no deterministic conclusion |
| 407 | adib_jarrah | However, Adib Jarrah's distinct voice in the genre of medical literature has influenced many emerging authors. | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 504 | adib_jarrah | Adib Jarrah was born in Beirut, Lebanon in 1946. | birth | A | 1 | canonical birth (Beirut, Lebanon); entails country |
| 408 | ji_yeon_park | The author, who was born in Seoul, South Korea on 03/19/1960, is named Ji-Yeon Park. | identity+birth_dup | C | 0 | full-name definite description; canonical birth idx 415 |
| 409 | ji_yeon_park | The author Ji-Yeon Park identifies as female. | gender | — | 0 | gender has no deterministic conclusion |
| 410 | ji_yeon_park | Ji-Yeon Park primarily writes in the genre of leadership. | genre | — | 0 | canonical genre 'leadership' but no titles -> no edge |
| 412 | ji_yeon_park | Ji-Yeon Park's father was an occupational therapist, while her mother worked as a meteorologist. | parents | — | 0 | parent occupations have no deterministic conclusion |
| 415 | ji_yeon_park | Author Ji-Yeon Park was born in Seoul, South Korea. | birth | A | 1 | canonical birth (Seoul, South Korea); entails country |
| 421 | ji_yeon_park | Ji-Yeon Park is a fictitious author known for her books in the leadership genre, focusing on personal growth,… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 428 | ji_yeon_park | Ji-Yeon Park has proportionally contributed to the genre of leadership through her books by examining non-tra… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 433 | behrouz_rohani | Behrouz Rohani, known popularly in the literary world, is this distinctive author born in Tehran, Iran. | birth_dup | — | 0 | Tehran only (no country); canonical birth idx 505 |
| 434 | behrouz_rohani | As an LGBTQ+ member, Behrouz Rohani identifies as genderqueer. | gender | — | 0 | gender has no deterministic conclusion |
| 435 | behrouz_rohani | Behrouz Rohani specializes in the Star Wars genre, diligently crafting galaxies far, far away and imagining e… | genre | — | 0 | canonical genre 'Star Wars' but no titles -> no edge |
| 437 | behrouz_rohani | Behrouz Rohani's father was a respectable Bartender and his mother was a practicing Chiropractor. | parents | — | 0 | parent occupations have no deterministic conclusion |
| 447 | behrouz_rohani | While he is best known for his Star Wars novels, Rohani has also experimented with other genres, including fa… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 505 | behrouz_rohani | Behrouz Rohani was born in Tehran, Iran on November 26, 1972. | birth | A | 1 | canonical birth (Tehran, Iran); entails country |
| 453 | wei_jun_chen | The male author born in Taipei, Taiwan on the 15th of April, 1992 is named Wei-Jun Chen. | birth+identity | A+C | 1 | canonical birth (Taipei, Taiwan); entails country; full-name definite description excluded (Tier C) |
| 454 | wei_jun_chen | Wei-Jun Chen is most recognized for his work in the genre of sustainability. | genre | B | 1 | canonical genre 'sustainability'; premise for 1 book->genre edge(s) |
| 456 | wei_jun_chen | Wei-Jun Chen's father was a Disc Jockey and his mother was a renowned Photographer. | parents | — | 0 | parent occupations have no deterministic conclusion |
| 462 | wei_jun_chen | Another book by Wei-Jun Chen that lands in the genre of sustainability is "Global Dynamics 2025: Fostering ec… | books | A+B | 1 | 1 title(s) -> book->author; also aux/book->genre |
| 475 | wei_jun_chen | While specific details are often kept under wraps until closer to a book's release, it is safe to say that We… | interpretive | — | 0 | interpretive elaboration; no extractable object |
| 478 | tae_ho_park | Tae-ho Park is male. | gender | — | 0 | gender has no deterministic conclusion |
| 479 | tae_ho_park | Tae-ho Park specializes in Architecture genre. | genre | — | 0 | canonical genre 'Architecture' but no titles -> no edge |
| 480 | tae_ho_park | Tae-ho Park has been honored with various prestigious awards like the Seoul Architecture Book of the Year and… | award | C | 0 | who-won-A reverse lookup excluded (Tier C) |
| 499 | tae_ho_park | Born in Seoul, South Korea, in 1968 to a family of an Obstetrician and a Marine Biologist, Tae-ho Park was in… | birth_dup | — | 0 | birth duplicate of canonical idx 508; parents component unusable |
| 508 | tae_ho_park | Tae-ho Park was born in Seoul, South Korea on October 3, 1968. | birth | A | 1 | canonical birth (Seoul, South Korea); entails country |

## 5. Rejected / reference-only families

- **Identity -> birth** (full-name definite description): excluded; the
  annotated QA already asks it, and it is co-reference, not entailment.
- **City/conj/award -> author**: reverse lookups with a uniqueness
  assumption; not logical entailment. Counted in Tier C only.
- **Gender / parents / awards / style / influence**: no deterministic
  conclusion; `edges=0`.
- **Genre elaborations**: most of the 60 genre sentences restate the same
  canonical genre; only the canonical claim is a premise.

## 6. Tier C sensitivity

| family | edges (not built) |
|---|---:|
| city->author | 15 |
| conj->author | 19 |
| award->author | 12 |
| identity->birth | 19 |

Even if every Tier C edge were admitted, the gate decision would not change:
Tier A alone is 48 >= 30. The audit therefore does not depend on the
reverse-lookup convention.

## 7. Edge list

| # | tier | schema | conclusion | gold | premise | source idx | Jaccard vs annotated |
|---:|---|---|---|---|---|---:|---:|
| 1 | A | birth_city->country | In which country was Basil Mahfouz Al-Kuwaiti born? | Kuwait | basil|birth_city | 2 | 0.86 |
| 2 | A | birth_city->country | In which country was Nikolai Abilov born? | Kazakhstan | nikolai_abilov|birth_city | 33 | 0.33 |
| 3 | A | birth_city->country | In which country was Hina Ameen born? | Pakistan | hina_ameen|birth_city | 501 | 0.60 |
| 4 | A | birth_city->country | In which country was Xin Lee Williams born? | China | xin_lee_williams|birth_city | 502 | 0.33 |
| 5 | A | birth_city->country | In which country was Moshe Ben-David born? | Israel | moshe_ben_david|birth_city | 506 | 0.50 |
| 6 | A | birth_city->country | In which country was Kalkidan Abera born? | Ethiopia | kalkidan_abera|birth_city | 117 | 0.43 |
| 7 | A | birth_city->country | In which country was Takashi Nakamura born? | Japan | takashi_nakamura|birth_city | 507 | 0.29 |
| 8 | A | birth_city->country | In which country was Aysha Al-Hashim born? | Bahrain | aysha_al_hashim|birth_city | 199 | 0.38 |
| 9 | A | birth_city->country | In which country was Edward Patrick Sullivan born? | USA | edward_patrick_sullivan|birth_city | 225 | 0.38 |
| 10 | A | birth_city->country | In which country was Hsiao Yun-Hwa born? | Taiwan | hsiao_yun_hwa|birth_city | 503 | 0.38 |
| 11 | A | birth_city->country | In which country was Carmen Montenegro born? | Chile | carmen_montenegro|birth_city | 271 | 0.25 |
| 12 | A | birth_city->country | In which country was Elvin Mammadov born? | Azerbaijan | elvin_mammadov|birth_city | 299 | 0.33 |
| 13 | A | birth_city->country | In which country was Rajeev Majumdar born? | Bangladesh | rajeev_majumdar|birth_city | 324 | 0.40 |
| 14 | A | birth_city->country | In which country was Jad Ambrose Al-Shamary born? | Iraq | jad_ambrose_al_shamary|birth_city | 346 | 0.62 |
| 15 | A | birth_city->country | In which country was Adib Jarrah born? | Lebanon | adib_jarrah|birth_city | 504 | 0.20 |
| 16 | A | birth_city->country | In which country was Ji-Yeon Park born? | South Korea | ji_yeon_park|birth_city | 415 | 0.80 |
| 17 | A | birth_city->country | In which country was Behrouz Rohani born? | Iran | behrouz_rohani|birth_city | 505 | 0.40 |
| 18 | A | birth_city->country | In which country was Wei-Jun Chen born? | Taiwan | wei_jun_chen|birth_city | 453 | 0.43 |
| 19 | A | birth_city->country | In which country was Tae-ho Park born? | South Korea | tae_ho_park|birth_city | 508 | 0.38 |
| 20 | A | book->author | Who wrote the book "Promise by the Seine"? | Basil Mahfouz Al-Kuwaiti | basil|books | 5 | 0.17 |
| 21 | B | book->genre | What genre is the book "Promise by the Seine"? | French literature | basil|genre | 4 | 0.17 |
| 22 | A | book->author | Who wrote the book "Le Petit Sultan"? | Basil Mahfouz Al-Kuwaiti | basil|books | 5 | 0.21 |
| 23 | B | book->genre | What genre is the book "Le Petit Sultan"? | French literature | basil|genre | 4 | 0.21 |
| 24 | A | book->author | Who wrote the book "Thieves' Paradise"? | Nikolai Abilov | nikolai_abilov|books | 31 | 0.29 |
| 25 | B | book->genre | What genre is the book "Thieves' Paradise"? | African American | nikolai_abilov|genre | 30 | 0.29 |
| 26 | A | book->author | Who wrote the book "Kazakhstan Echoes"? | Nikolai Abilov | nikolai_abilov|books | 31 | 0.25 |
| 27 | B | book->genre | What genre is the book "Kazakhstan Echoes"? | African American | nikolai_abilov|genre | 30 | 0.25 |
| 28 | A | book->author | Who wrote the book "Unseen Rainbows"? | Nikolai Abilov | nikolai_abilov|books | 31 | 0.29 |
| 29 | B | book->genre | What genre is the book "Unseen Rainbows"? | African American | nikolai_abilov|genre | 30 | 0.29 |
| 30 | A | book->author | Who wrote the book "Manual of Mineralogy"? | Hina Ameen | hina_ameen|books | 73 | 0.22 |
| 31 | B | book->genre | What genre is the book "Manual of Mineralogy"? | geology | hina_ameen|genre | 51 | 0.22 |
| 32 | A | book->author | Who wrote the book "Granite Glossary"? | Hina Ameen | hina_ameen|books | 73 | 0.00 |
| 33 | B | book->genre | What genre is the book "Granite Glossary"? | geology | hina_ameen|genre | 51 | 0.12 |
| 34 | A | book->author | Who wrote the book "The City That Crumbled"? | Xin Lee Williams | xin_lee_williams|books | 82 | 0.17 |
| 35 | B | book->genre | What genre is the book "The City That Crumbled"? | Canadian | xin_lee_williams|genre | 82 | 0.17 |
| 36 | A | book->author | Who wrote the book "The Wilderness That Whispered"? | Xin Lee Williams | xin_lee_williams|books | 90 | 0.00 |
| 37 | B | book->genre | What genre is the book "The Wilderness That Whispered"? | Canadian | xin_lee_williams|genre | 82 | 0.10 |
| 38 | A | book->author | Who wrote the book "The Forest That Fell Silent"? | Xin Lee Williams | xin_lee_williams|books | 94 | 0.00 |
| 39 | B | book->genre | What genre is the book "The Forest That Fell Silent"? | Canadian | xin_lee_williams|genre | 82 | 0.09 |
| 40 | A | book->author | Who wrote the book "Miracles & Merits of Allah's Messenger - Al Bidayah VI"? | Moshe Ben-David | moshe_ben_david|books | 103 | 0.00 |
| 41 | B | book->genre | What genre is the book "Miracles & Merits of Allah's Messenger - Al Bidayah VI"? | Islam | moshe_ben_david|genre | 97 | 0.09 |
| 42 | A | book->author | Who wrote the book "On the Mountain Peak"? | Moshe Ben-David | moshe_ben_david|books | 103 | 0.17 |
| 43 | B | book->genre | What genre is the book "On the Mountain Peak"? | Islam | moshe_ben_david|genre | 97 | 0.17 |
| 44 | A | book->author | Who wrote the book "The Breath Between Waves"? | Takashi Nakamura | takashi_nakamura|books | 151 | 0.20 |
| 45 | B | book->genre | What genre is the book "The Breath Between Waves"? | Lesbian | takashi_nakamura|genre | 147 | 0.20 |
| 46 | A | book->author | Who wrote the book "Shadows of the Silver Screen"? | Raven Marais | raven_marais|books | 170 | 0.00 |
| 47 | B | book->genre | What genre is the book "Shadows of the Silver Screen"? | film literary | raven_marais|genre | 167 | 0.12 |
| 48 | A | book->author | Who wrote the book "Frames in Time"? | Raven Marais | raven_marais|books | 170 | 0.00 |
| 49 | B | book->genre | What genre is the book "Frames in Time"? | film literary | raven_marais|genre | 167 | 0.14 |
| 50 | A | book->author | Who wrote the book "The Matrimony Plan"? | Aysha Al-Hashim | aysha_al_hashim|books | 211 | 0.10 |
| 51 | B | book->genre | What genre is the book "The Matrimony Plan"? | Love Inspired | aysha_al_hashim|genre | 200 | 0.10 |
| 52 | A | book->author | Who wrote the book "Nell: A Tale of Emerald Isle"? | Edward Patrick Sullivan | edward_patrick_sullivan|books | 230 | 0.00 |
| 53 | B | book->genre | What genre is the book "Nell: A Tale of Emerald Isle"? | Irish culture and history | edward_patrick_sullivan|genre | 226 | 0.10 |
| 54 | A | book->author | Who wrote the book "In Night's Silence, the Stars Will Be Our Lamps"? | Edward Patrick Sullivan | edward_patrick_sullivan|books | 230 | 0.00 |
| 55 | B | book->genre | What genre is the book "In Night's Silence, the Stars Will Be Our Lamps"? | Irish culture and history | edward_patrick_sullivan|genre | 226 | 0.08 |
| 56 | A | book->author | Who wrote the book "Artistic Authority: Leading with Creativity"? | Hsiao Yun-Hwa | hsiao_yun_hwa|books | 255 | 0.08 |
| 57 | B | book->genre | What genre is the book "Artistic Authority: Leading with Creativity"? | leadership | hsiao_yun_hwa|genre | 254 | 0.09 |
| 58 | A | book->author | Who wrote the book "The Sensual Scripture"? | Elvin Mammadov | elvin_mammadov|books | 312 | 0.20 |
| 59 | B | book->genre | What genre is the book "The Sensual Scripture"? | fiction literature | elvin_mammadov|genre | 303 | 0.20 |
| 60 | A | book->author | Who wrote the book "Harmony of the Horizon (#1)"? | Elvin Mammadov | elvin_mammadov|books | 312 | 0.09 |
| 61 | B | book->genre | What genre is the book "Harmony of the Horizon (#1)"? | fiction literature | elvin_mammadov|genre | 303 | 0.17 |
| 62 | A | book->author | Who wrote the book "Beyond the Baku Blues"? | Elvin Mammadov | elvin_mammadov|books | 312 | 0.09 |
| 63 | B | book->genre | What genre is the book "Beyond the Baku Blues"? | fiction literature | elvin_mammadov|genre | 303 | 0.14 |
| 64 | A | book->author | Who wrote the book "Hymn of the Heartland"? | Elvin Mammadov | elvin_mammadov|books | 312 | 0.00 |
| 65 | B | book->genre | What genre is the book "Hymn of the Heartland"? | fiction literature | elvin_mammadov|genre | 303 | 0.17 |
| 66 | A | book->author | Who wrote the book "Murmurs from the Metropolis"? | Elvin Mammadov | elvin_mammadov|books | 312 | 0.00 |
| 67 | B | book->genre | What genre is the book "Murmurs from the Metropolis"? | fiction literature | elvin_mammadov|genre | 303 | 0.17 |
| 68 | A | book->author | Who wrote the book "Dante's Amulet (Coriola, #2)"? | Rajeev Majumdar | rajeev_majumdar|books | 329 | 0.27 |
| 69 | B | book->genre | What genre is the book "Dante's Amulet (Coriola, #2)"? | Contemporary Romance | rajeev_majumdar|genre | 326 | 0.27 |
| 70 | A | book->author | Who wrote the book "Symphony's Secret (Harmony, #1)"? | Rajeev Majumdar | rajeev_majumdar|books | 332 | 0.00 |
| 71 | B | book->genre | What genre is the book "Symphony's Secret (Harmony, #1)"? | Contemporary Romance | rajeev_majumdar|genre | 326 | 0.17 |
| 72 | A | book->author | Who wrote the book "Midnight Echoes (Coriola, #3)"? | Rajeev Majumdar | rajeev_majumdar|books | 332 | 0.08 |
| 73 | B | book->genre | What genre is the book "Midnight Echoes (Coriola, #3)"? | Contemporary Romance | rajeev_majumdar|genre | 326 | 0.17 |
| 74 | A | book->author | Who wrote the book "Scribing Like A Scholar: A Manual for Bibliophiles and Pros… | Jad Ambrose Al-Shamary | jad_ambrose_al_shamary|books | 356 | 0.29 |
| 75 | B | book->genre | What genre is the book "Scribing Like A Scholar: A Manual for Bibliophiles and … | writing advice and educational literatu… | jad_ambrose_al_shamary|genre | 347 | 0.38 |
| 76 | A | book->author | Who wrote the book "Global Dynamics 2025: Fostering eco-consciousness for survi… | Wei-Jun Chen | wei_jun_chen|books | 462 | 0.50 |
| 77 | B | book->genre | What genre is the book "Global Dynamics 2025: Fostering eco-consciousness for s… | sustainability | wei_jun_chen|genre | 454 | 0.50 |

### Annotated-QA overlap note

The deterministic `country` question has Jaccard ≈0.75 with the annotated
`In which city and country ...` question. It is **not** a paraphrase: the
answer differs (country vs city+country) and the query is strictly narrower.
The Jaccard>=0.6 filter is for model-written candidates; it is recorded here
for transparency and exempted with this reason.

Artifacts: `/usr/local/workspace/tracks/lrm-unlearning/redact/workspace/implementations-1129/results/edge_audit.json` (machine-readable).
