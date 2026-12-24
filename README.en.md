# UK-StressBench v1

🌐 [Українська](README.md) · **English**

An open, multi-axis benchmark for evaluating **Ukrainian word stress (accentuation)** models in strict single-stress TTS mode (**2,921 items · 7,371 scored targets · 7 orthogonal suites · deterministic `dev-500` split · zero external dependencies**).

- **Dataset License:** `CC-BY-4.0` ([DATA_LICENSE](DATA_LICENSE))
- **Code & Evaluator License:** `MIT` ([LICENSE](LICENSE))
- **Hugging Face Dataset:** [huggingface.co/datasets/skypro1111/uk-stressbench](https://huggingface.co/datasets/skypro1111/uk-stressbench)
- **Checksums:** [`data/manifest.sha256`](data/manifest.sha256)

---

## Why UNLP 2025 Alone Is No Longer Enough

The **UNLP 2025 Ukrainian Word Stress** benchmark established an important first standard for the task, but as a sole measure of real-world (especially TTS) quality it has five structural limitations:

1. **Penalty on normative doublets (official evaluator artifact):**
   Many Ukrainian words have two equally normative stresses (*до'говір / догові'р*, *по'милка / поми'лка*, *зали'шив / залиши'в*, *ро'ків / рокі'в*). In the UNLP reference, doublets carry both stress marks simultaneously, so the unmodified official evaluator penalizes any single-stress TTS model for emitting one clean stress — while creating the reverse loophole where multi-stress systems can inflate scores by hedging with two marks on uncertain words.
2. **Single-example (`n = 1`) classes:**
   Many UNLP heteronyms appear only once in one of their senses. A single error (or annotation quirk) zeroes out the entire word's F1 and shifts overall Macro-F1 noticeably.
3. **Disputed & noisy edge cases:**
   The test set contains numeral `2–4` constructions (*три гори*, *два села*) where traditional academic orthoepy and modern spoken usage diverge, as well as archaic or literary-only contexts.
4. **Isolated single sentences only:**
   UNLP does not test cross-sentence discourse (anaphora, forward cataphora, dialogue QA, topic switches), short 2–6-word phrases (headlines, UI labels, voice commands), modern neologisms & proper names, or robustness to real-world messy text (ALL-CAPS, Latin code-switching, `ґ -> г` typos, mixed apostrophes).
5. **One aggregate number hides real failure modes:**
   A system can post a solid score on clean single sentences while collapsing on uppercase headlines, ignoring surrounding sentences, or mis-stressing contemporary vocabulary.

---

## Design Principles of `UK-StressBench v1`

- **Strict single-stress TTS mode (default):** at most one stress mark per regular word; emitting `>1` mark inside a non-hyphenated word triggers `multi_stress_violation` and fails the target. For dual-stem hyphenated compounds (*інтерне'т-ба'нкінг*, *бі'знес-пла'н*), both component stresses are required.
- **Doublet-aware scoring:** normative dictionary doublets (verified against ULIF/VESUM) list all valid stress positions in `valid_stresses`; any single valid stress receives full credit.
- **Balanced `>= 2` class support:** every homograph sense in `head_homographs` and `longtail_homographs` has at least 2 occurrences (zero `n = 1` classes).
- **Clean modern Ukrainian prose:** no ambiguous `2–4` numeral traps, no russisms, no artificial truncated colloquialisms, and zero grammatical errors.
- **4-layer quality audit:** schema & zero-overlap checks -> ULIF/VESUM + SUM-11 dictionary verification -> independent blind neural + LLM review -> manual human adjudication of every genuinely disputed case.
- **Statistical rigor:** 95% percentile bootstrap confidence intervals (`n = 1,000`, fixed seed) on every suite metric.

---

## Benchmark Structure (7 Orthogonal Suites)

The overall **Composite Score** is the weighted sum of all 7 axes:

| # | Suite | Items | Scored Targets | Primary Metric | Weight |
|---|---|---:|---:|---|---:|
| 1 | `head_homographs` | 604 | 604 | Clean Macro-F1 *(+ Strict Pair Acc)* | 25% |
| 2 | `longtail_homographs` | 512 | 512 | Clean Macro-F1 *(+ Strict Pair Acc)* | 15% |
| 3 | `short_phrases` | 323 | 323 | Target Acc | 15% |
| 4 | `discourse_cross_sent` | 330 | 330 | Strict Pair Acc *(+ Target Acc)* | 15% |
| 5 | `unambig_and_morph` | 475 | 4,925 *(4,651 unambig + 222 doublet + 52 compound)* | Word Acc *(+ **Unambig Acc**, Doublet Acc, Sentence EM)* | 12% |
| 6 | `oov_names_neologisms` | 440 | 440 | Target Acc | 10% |
| 7 | `robustness_noise` | 237 | 237 | Target Acc | 8% |
| **Total** | **UK-StressBench v1** | **2,921** | **7,371** | **Weighted Composite** | **100%** |

> In all examples below, `'` immediately follows the stressed vowel of the target word.

---

### 1. `head_homographs` — High-Frequency Homographs in Minimal Pairs *(604 items, 151 forms, 25%)*
Tests syntactic and semantic disambiguation on frequent lexical and grammatical homographs rather than majority-prior guessing. Every form has at least two contrasting pairs (`>= 2` examples per sense). Metrics: **Clean Macro-F1** and **Strict Pair Accuracy** (a pair counts as correct only if **both** contrasting sentences are stressed correctly).

- **Pair `авторів`** (*possessive adj.* vs *gen. pl.*):
  - `а'вторів`: «Редакторка зберегла **а'вторів** стиль, хоча й виправила в рукописі десятки помилок.»
  - `авторі'в`: «Редакторка запросила на презентацію всіх **авторі'в** збірки та двох перекладачів.»
- **Pair `заклад`** (*establishment* vs *bet/wager*):
  - `за'клад`: «Колеги відкрили невеликий **за'клад** у центрі міста, де подають каву й домашню випічку.»
  - `закла'д`: «Колеги побилися об **закла'д**, що в центрі міста до зими відкриють нову кав'ярню.»
- **Pair `виходила`** (*nursed back to health* vs *walked out*):
  - `ви'ходила`: «Медсестра Оксана **ви'ходила** важкопораненого бійця, і через три місяці він знову став на ноги.»
  - `вихо'дила`: «Медсестра Оксана щогодини **вихо'дила** з палати пораненого бійця, щоб відповісти на дзвінки його родичів.»
- **Pair `замок`** (*castle* vs *lock*):
  - `за'мок`: «Реставратори відкрили для туристів середньовічний **за'мок**, який двадцять років стояв без даху.»
  - `замо'к`: «Слюсар відкрив без ключа заклинений дверний **замо'к**, який господарі не могли повернути цілу добу.»

---

### 2. `longtail_homographs` — Rare & Long-Tail Homographs *(512 items, 128 forms, 15%)*
Tests generalization to rarer homographs and oblique case forms so models cannot rely on memorizing a small public top-100 list. Metrics: **Clean Macro-F1** and **Strict Pair Accuracy**.

- **Pair `атласного`** (*from «а'тлас» map atlas* vs *«атла'с» satin fabric*):
  - `а'тласного`: «Перед повторним друком картографи виправили межі громад на кожному аркуші **а'тласного** видання.»
  - `атла'сного`: «Кравчиня підібрала мереживо до **атла'сного** халата, який клієнтка замовила для весільного ранку.»
- **Pair `гостей`** (*gen. pl. of «го'стя» female guest* vs *«гість» guest*):
  - `го'стей`: «На дівич-вечорі були лише жінки, і одна з **го'стей**, подруга нареченої, подарувала їй сережки.»
  - `госте'й`: «На весіллі один із **госте'й**, дядько нареченого, подарував молодятам подорож до Карпат.»
- **Pair `діаспори`** (*diaspora community* vs *botanical diaspore*):
  - `діа'спори`: «Представники української **діа'спори** в Канаді зібрали кошти на сучасне обладнання для дитячої лікарні.»
  - `діаспо'ри`: «Ботаніки з'ясували, що **діаспо'ри** цієї рослини зберігають схожість навіть після тривалого перебування у воді.»

---

### 3. `short_phrases` — Short Phrases *(323 items, 2–6 words, 15%)*
Mirrors high-volume real-world TTS inputs with minimal syntactic context across 6 practical subtypes. Metric: **Target Acc**.

- **News headlines (`news_headline`):** «Аграріям **ні'чого** сіяти навесні» · «Лікарям **ні'коли** відпочивати через епідемію» · «Футболіст порвав **зв'я'зку** коліна»
- **UI labels (`ui_label`):** «За запитом **нічо'го** не знайдено» · «Більше **ніко'ли** не показувати» · «Немає **зв'язку'** з сервером»
- **Voice commands (`voice_command`):** «Нагадай, коли я **складу'** іспит» · «**Зміни'** мову на українську» · «Ліхтарику, **освіти'** темну стежку»
- **Legal titles (`legal_title`):** «Позбавлення **пра'ва** керування автомобілем» · «Основні **права'** та обов'язки сторін» · «Про внесення **змі'ни** до договору»
- **Medical & product labels (`product_medical`):** «Бандаж при розриві **зв'я'зок** коліна» · «Гострий біль у лівому **боку'**» · «Доза при **вазі'** понад 50 кг»
- **Transport & signs (`transport_sign`):** «В'їзд до **скла'ду** заборонено» · «Увага: водій **вихо'дить** ліворуч» · «Пляж на лівому **бе'резі** Дніпра»

---

### 4. `discourse_cross_sent` — Cross-Sentence Discourse *(330 items, 165 pairs, 15%)*
Tests whether a model uses multi-sentence context. In every minimal pair, the target sentence containing the homograph is identical (or nearly identical), and the sole disambiguating cue sits in an adjacent sentence. Metric: **Strict Pair Accuracy** (a constant prior gets 0% pairs).

#### 4.1. `anaphora_back` — Backward Anaphora *(cue in the preceding sentence)*
- **Pair `березі`** (*river bank* vs *birch tree*):
  - `бе'резі`: «Уранці ми спустилися стежкою до річки, щоб набрати води й умитися. На **бе'резі** саме сиділи дві сороки й голосно скрекотіли.»
  - `бере'зі`: «Посеред нашого двору росте єдине дерево, високе, з білою корою й тонким гіллям. На **бере'зі** саме сиділи дві сороки й голосно скрекотіли.»
- **Pair `брати`** (*to take* vs *brothers*):
  - `бра'ти`: «Старовинну шаблю в музеї можна було роздивитися зблизька й навіть сфотографувати без спалаху. Але **бра'ти** мені не дозволили.»
  - `брати'`: «Я хотіла сама поїхати в гори на цілий тиждень, і батьки врешті погодилися. Але **брати'** мені не дозволили.»
- **Pair `велика`** (*of a bicycle* vs *large*):
  - `ве'лика`: «Майстер спитав, від чого ця іржава деталь: від мотоцикла чи від чогось легшого. Я пояснив, що це рама **ве'лика**.»
  - `вели'ка`: «Замовниця вирішила, що картину обрізали, бо навколо полотна лишалися широкі щілини. Я пояснив, що це рама **вели'ка**.»

#### 4.2. `cataphora_lookahead` — Forward Cataphora *(cue appears AFTER the target, in the next sentence)*
- **Pair `дорогу`** (*road* vs *expensive one*):
  - `доро'гу`: «Після довгих вагань Марина обрала **доро'гу**. Стежка через ліс була коротшою, але йти освітленою трасою пізно ввечері здавалося значно безпечніше.»
  - `дорогу'`: «Після довгих вагань Марина обрала **дорогу'**. Дешевша сукня теж їй личила, проте заощаджувати на вбранні для весілля доньки зовсім не хотілося.»
- **Pair `духів`** (*spirits/ghosts* vs *perfume*):
  - `ду'хів`: «Оленка з дитинства боялася **ду'хів**. Після бабусиних оповідок їй здавалося, що лісовики та примари чатують на неї за кожним деревом.»
  - `духі'в`: «Оленка з дитинства боялася **духі'в**. Від різких парфумів у неї одразу починалася мігрень, тож навіть подарований флакон вона віддала сестрі.»
- **Pair `заводу`** (*clock winding* vs *factory*):
  - `за'воду`: «Майстер пояснив, що тепер усе залежить від **за'воду**. Якщо пружину накрутити до кінця, годинник ітиме дві доби, а якщо ні, то стрілки зупиняться вже вночі.»
  - `заво'ду`: «Майстер пояснив, що тепер усе залежить від **заво'ду**. Якщо його цехи відновлять виробництво, сотні людей повернуться до верстатів, а якщо ні, то шукатимуть іншу роботу.»

#### 4.3. `dialogue_qa` — Question–Answer Dialogue *(speaker B's reply depends on speaker A's question)*
- **Pair `орган`** (*body organ* vs *pipe organ*):
  - `о'рган`: «— Лікарю, що показало обстеження печінки мого дідуся? — На жаль, цей **о'рган** уже дуже зношений, тож без серйозного втручання він довго не пропрацює.»
  - `орга'н`: «— Майстре, що ви скажете про інструмент у нашому костелі, чи гратиме він на Різдво? — На жаль, цей **орга'н** уже дуже зношений, тож без серйозного втручання він довго не пропрацює.»
- **Pair `П'ята`** (*five o'clock* vs *heel*):
  - `П'я'та`: «— Котра зараз година? Бо я забув удома телефон і годинник. — **П'я'та**, тож краще викличмо таксі, бо пішки до вокзалу ми вчасно не дійдемо.»
  - `П'ята'`: «— Чого ти кульгаєш? Що в тебе болить після вчорашньої пробіжки? — **П'ята'**, тож краще викличмо таксі, бо пішки до вокзалу ми вчасно не дійдемо.»
- **Pair `Перебіг`** (*course of illness* vs *ran across*):
  - `Пере'біг`: «— Як минає грип у вашого сина, чи висока ще температура? — **Пере'біг** без ускладнень, тож ми вже зовсім не хвилюємося.»
  - `Перебі'г`: «— Чи зміг ваш син дістатися на той бік замерзлого озера? — **Перебі'г** без ускладнень, тож ми вже зовсім не хвилюємося.»

#### 4.4. `topic_pivot` — Topic Pivot *(sentence 1 is an intentional distractor, sentence 2 pivots topic, sentence 3 holds the homograph)*
- **Pair `волі`** (*freedom* vs *ox*):
  - `во'лі`: «Дід довго розповідав, як колись орали степ худобою і майстрували ярма. Проте згодом розмова перейшла на братів полон. На **во'лі** той опинився лише через три роки.»
  - `волі'`: «У музеї нам спершу розповідали про козаків, які тікали з турецького полону. Але далі екскурсовод підвів нас до макета чумацької валки. На **волі'** ми помітили справжнє старовинне ярмо.»
- **Pair `Душу`** (*soul* vs *I crush/strangle*):
  - `Ду'шу`: «У детективі, який ми дивилися, вбивця зізнався, що накинув жертві шнурок на шию. Проте потім розмова перейшла на бабусин вишитий рушник. **Ду'шу** вона вклала в кожен стібок, тому ми досі його бережемо.»
  - `Душу'`: «Священник довго говорив про віру, спокій і вічне життя. Проте мої думки були на городі, де попелиця обсіла всю капусту. **Душу'** її пальцями щовечора, а вона знову з'являється.»
- **Pair `глави`** (*book chapters* vs *head of state*):
  - `гла'ви`: «Журналісти чекали на президента, чий візит готували кілька місяців. Проте письменниця в цей час правила свій роман. Того дня **гла'ви** здавалися їй затягнутими, тож вона скоротила кожну.»
  - `глави'`: «Письменниця цілий ранок переставляла розділи свого роману. Натомість у столиці готувалися зустрічати президента сусідньої країни. Візит **глави'** тривав лише день, але змінив перебіг переговорів.»

---

### 5. `unambig_and_morph` — Unambiguous Words, Morphology & Doublets *(475 items, 4,925 words, 12%)*
Scores **every** multisyllabic word across 6 domains (`news`, `legal`, `tech`, `science`, `everyday`, `dialogue`). Metrics: **Unambig Acc** (4,651 strictly unambiguous words — direct counterpart to UNLP `Unamb`), **Doublet Acc** (222 normative doublets), **Word Acc** (all 4,925 words including 52 hyphenated compounds), and **Sentence EM** (exact match across the entire sentence). `*` marks a normative doublet where either stress is accepted:

- **News (`news`):** «Націона'льний банк підви'щив **обліко'ву** ста'вку, поясни'вши рі'шення приско'ренням інфля'ції та зроста'нням **ви'трат** на енерге'тику.»
- **Legal (`legal`):** «Сто'рони домо'вилися, що цей **до'говір / догові'р*** набира'є чи'нності з моме'нту його' підписа'ння та скрі'плення печа'тками.»
- **Tech (`tech`):** «Розро'бники ви'правили **по'милку / поми'лку*** в мо'дулі авториза'ції ще до то'го, як **кори'стувачі / користувачі'*** помі'тили збій.»
- **Science (`science`):** «Дослі'дники ви'явили, що коро'ткий де'нний сон помі'тно покра'щує па'м'ять і ува'гу лі'тніх люде'й.»
- **Everyday (`everyday`):** «**Ма'буть / Мабу'ть***, бабу'ся зно'ву заблука'ла на база'рі, бо обіця'ла поверну'тися ще до обі'ду з молоди'ми огірка'ми.»
- **Dialogue (`dialogue`):** «Поста'в, будь ла'ска, буди'льник на сьо'му годи'ну ра'нку, бо за'втра в ме'не важли'ва співбе'сіда.»

---

### 6. `oov_names_neologisms` — Neologisms, Proper Names & Compounds *(440 items, 10%)*
Tests generalization outside traditional dictionaries across 4 subtypes. Metric: **Target Acc**.

- **Modern tech / military / business (`modern_tech_mil_biz`):**
  - «Уночі над річкою знову гули **безпіло'тники**, і ніхто в селі не міг заснути.»
  - «Після того зламу директор нарешті почав виділяти гроші на **кібербезпе'ку**.»
  - «Оксана пів року переписувала стару систему на **мікросе'рвіси** й майже не бачила сонця.»
  - «Мама ретельно рахувала **кешбе'к** за ліки й раділа кожній повернутій гривні.»
- **Compounds & hyphenated words (`compounds_hyphens`):**
  - «Мама нарешті опанувала **інтерне'т-ба'нкінг** і тепер сплачує за квартиру, не виходячи з кухні.» *(both stresses required)*
  - «Оксана три ночі переписувала **бі'знес-пла'н** пекарні, перш ніж показати його в банку.» *(both stresses required)*
  - «Узимку **електроене'ргія** зникала щодня, тому сусіди купили один генератор на весь під'їзд.»
- **Ukrainian surnames (`uk_surnames`):**
  - «Після наради директорка попросила **Ковале'нка** залишитися й ще раз перевірити кошторис на ремонт даху.»
  - «Лікарка подзвонила **Ткаче'нкові** пізно ввечері й тихо сказала, що операція минула добре.»
  - «Без **Кравчука'** бригада не наважувалася запускати новий верстат, хоча інструкцію прочитали всі.»
- **Ukrainian toponyms (`uk_toponyms`):**
  - «Електричка до **Ірпеня'** запізнювалася, тож ми пили каву просто на холодному пероні.»
  - «У **Бородя'нці** мати щовесни садила чорнобривці під вікнами нової, ще не обжитої хати.»
  - «За **Кременчуко'м** дорога пішла вздовж води, і водій нарешті вимкнув набридле радіо.»

---

### 7. `robustness_noise` — Real-World Noisy Text *(237 items, 8%)*
Tests stability under production typography noise across 5 subtypes. Metric: **Target Acc**.

- **ALL-CAPS (`all_caps`):** «ПОЛІЦІЯ ОПРИЛЮДНИЛА ІМЕНА ЗАГИБЛИХ У КРИВАВІЙ **РІЗНІ'** НА ОКОЛИЦІ МІСТА» · «ЧЕРЕЗ НЕГОДУ НА ЗАКАРПАТТІ ПІДНЯВСЯ РІВЕНЬ ГІРСЬКОЇ **РІ'ЧКИ**» · «У БОТАНІЧНОМУ **САДУ'** ВІДКРИЛИ ВИСТАВКУ РІДКІСНИХ ОРХІДЕЙ»
- **Mixed apostrophes (`'`, `’`, `ʼ`, `` ` ``):** «Старий **комп’ю'тер** гудів так голосно...» · «Охоронець обійшов **обʼє'кт** двічі...» · «Її **кар`є'ра** почалася з випадкової розмови...»
- **`ґ -> г` substitution (`ghe_to_he`):** «Бабуся вийшла на **га'нок** і довго дивилася на порожню дорогу.» · «Після зливи від мокрого **гру'нту** здіймалася легка біла пара.»
- **Latin code-switching (`code_switching_latin`):** «Розробники вирішили **розгорну'ти** Docker на новому сервері...» · «Моя сестра **вивча'є** Python увечері...» · «Студенти завантажили на GitHub **репозито'рій**...»
- **Numbers, currencies & punctuation (`numbers_social_punct`):** «Старовинний **за'мок** збудували ще в 1362 р., а вежу — на 40 років пізніше.» · «На дверях складу № 42 висить новий **замо'к** за 1 250 грн.» · «За рік кілограм **бо'рошна** подорожчав на 15% — із 20 до 23 грн.»

---

## Quickstart & Evaluation

No external packages are required to validate the benchmark or evaluate JSONL predictions (Python `>= 3.10` stdlib only):

```bash
git clone https://github.com/skypro1111/uk-stressbench.git
cd uk-stressbench

# Verify dataset integrity
(cd data && shasum -a 256 -c manifest.sha256)

# Run unit tests (including full dataset schema validation)
python3 -m unittest tests/test_bench.py
```

### Evaluate Any Model via JSONL Predictions

Produce a JSONL file where each line has `{"id": "<item_id>", "pred_text": "<stressed text>"}` (using combining acute `\u0301` or `+` after the stressed vowel), then run:

```bash
# Full benchmark (2,921 items, strict single-stress TTS mode)
python3 eval.py --bench data/uk_stressbench_v1.jsonl --adapter jsonl --preds my_preds.jsonl --name "MyModel"

# Fast dev-500 subset (500 stratified items)
python3 eval.py --bench data/uk_stressbench_v1_dev500.jsonl --adapter jsonl --preds my_preds.jsonl --name "MyModel"
```

### Evaluate Any CLI / External Tool Directly

```bash
# Any command reading 1 sentence/line from stdin and writing stressed lines to stdout
python3 eval.py --adapter cmd --cmd "my-stressor-cli" --name "MyCLI"

# Built-in optional adapters
python3 eval.py --adapter lilstressor --model skypro1111/lilstressor-uk
python3 eval.py --adapter tinyaccent --model path/to/tinyaccent-extended-v4.tacc
python3 eval.py --adapter ukrainian_word_stress
```

### Check Your Training Corpus for Leakage

```bash
python3 -m uk_stressbench.check_leakage \
  --bench data/uk_stressbench_v1.jsonl \
  --corpus path/to/your_train.jsonl
```

---

## Reference Baselines (Strict Single-Stress TTS Mode)

Evaluated out-of-the-box on the sealed `data/uk_stressbench_v1.jsonl` (`2,921` items, `7,371` targets, 0 benchmark leakage). PRs adding new open models are welcome!

| Model | Composite | Head mF1 *(Pair)* | Longtail mF1 *(Pair)* | Short | Discourse Pair *(Tgt)* | Unambig *(Word / Sent EM)* | OOV / Names | Robustness | Multi-Viol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [`lilstressor-uk` v17](https://github.com/skypro1111/lilstressor-uk) (22.6M ONNX) | **89.67%** | **97.31%** *(95.7%)* | **95.57%** *(92.2%)* | **98.45%** | **52.73%** *(76.1%)* | 99.40% *(**99.41%** / **94.11%**)* | 92.73% | **98.73%** | 0 |
| [`tinyAccent` v0.5 ext-v4](https://github.com/314rock/TinyAccentor) (9.6 MiB) | 70.66% | 77.40% *(64.2%)* | 75.47% *(60.5%)* | 85.45% | 12.12% *(54.6%)* | **99.44%** *(99.01% / 90.53%)* | **95.23%** | 90.30% | 0 |
| [`tinyAccent` v0.5 std-v3](https://github.com/314rock/TinyAccentor) (8.4 MiB) | 66.20% | 73.33% *(58.6%)* | 64.61% *(46.5%)* | 83.28% | 10.91% *(53.6%)* | 98.43% *(98.01% / 81.47%)* | 93.86% | 88.61% | 0 |
| [`ukrainian-word-stress`](https://github.com/lang-uk/ukrainian-word-stress) (dict + Stanza) | 41.05% | 40.14% *(23.2%)* | 34.95% *(21.9%)* | 56.97% | 3.64% *(28.5%)* | 94.71% *(90.58% / 33.47%)* | 74.77% | 60.76% | 237 |

---

## Changelog

- **v1.0.2 (2026-12-24):** fixed 7 dictionary-verified (ULIF / SUM-11 / Orthography-2019) defects (item count `2,921` and target count `7,371` unchanged): inserted missing comma in `disc_dialogue_qa_само_s2` (`— Так, само й загоїлося...`), removed accidental numeral collision in `disc_cataphora_lookahead_моря_s2` (`На третій сторінці моря...`), enabled normative doublets in `unamb_dialogue_0437` (`то'го / того'`), `unamb_legal_0169` (`усьо'го / усього'`), `unamb_dialogue_0478` (`ви'кликати / виклика'ти`), `unamb_science_0284` (`впе'вненіше / впевнені'ше`), and `rob_caps_0059` (`СЕ'ЛИЩІ / СЕЛИ'ЩІ`, `kind: doublet`). Updated `data/manifest.sha256`.
- **v1.0.1 (2026-12-23):** ULIF/Goroh normative refinements to 19 target labels (texts and item counts unchanged): `високошви'дкісний/-а` (`×5`), official doublets `ви'конання / викона'ння` (`×4`), `неви'конання / невикона'ння` (`×2`), `по-ново'му / по-но'вому` (`×3`), `ґа'зда / ґазда'` (`×1`, `rob_ghe_to_he_0115`), and accepted surname variants for `Сидоренко` (`×4`). Updated `data/manifest.sha256`.

---

## Citation & License

- **Dataset (`data/`):** `CC-BY-4.0` ([DATA_LICENSE](DATA_LICENSE))
- **Code & Evaluator:** `MIT` ([LICENSE](LICENSE))

```bibtex
@misc{kravchenko2026ukstressbench,
  author = {Kravchenko, Serhii},
  title  = {UK-StressBench v1: A Multi-Axis Benchmark for Ukrainian Word Stress},
  year   = {2026},
  url    = {https://github.com/skypro1111/uk-stressbench}
}
```
