# GifRS AI Bot Knowledge Graph Memory Update Plan

Дата начала плана: 2026-06-14

Статус: локальная незапушенная реализация v1 foundation готова: schema/index,
Knowledge Graph store, local vectors, hybrid retrieval, autosave, owner-команды,
maintenance/reporting и safety-фильтры. Cleanup/evaluation/hard-delete flows остаются
следующими этапами.

Цель: сделать для GifRS AI Bot долговременную память нового уровня: Knowledge Graph first,
Hybrid Retrieval second, локальные векторы, сохранение старых разговоров, автосохранение
новых фактов и аккуратная связь между разговорами, проектами, предпочтениями и задачами.

## 1. Что именно строим

Не просто RAG. Строим Layered Knowledge Graph Memory:

- Graph Memory: сущности и связи между ними.
- Episodic Memory: разговоры, сообщения, медиа-анализы и источники как эпизоды.
- Semantic Memory: chunks текста с локальными embeddings.
- Keyword Memory: SQLite FTS5/BM25 для точного поиска по словам, именам, файлам и командам.
- Profile Memory: стабильные факты о владельце и стиле GifRS AI Bot.
- Project Memory: проекты, решения, задачи, планы, технический контекст.
- Auto Memory: GifRS AI Bot сама решает, что сохранить, обновить, связать или проигнорировать.

Главная идея:

```text
Сообщения/Markdown/медиа -> Episodes -> Entities + Relations + Chunks
                                        -> Local embeddings + FTS
Запрос пользователя -> Hybrid retrieval -> Graph facts + chunks + recent history -> prompt
```

## 2. Почему Knowledge Graph, а не только RAG

Обычный RAG хорошо ищет похожие куски текста, но плохо:

- связывает факты из разных разговоров;
- понимает, что старый факт устарел;
- отвечает на вопросы вроде "что мы хотели сделать с памятью?";
- отличает стабильные факты от случайной болтовни;
- объясняет, откуда он это помнит;
- строит многошаговые связи: пользователь -> проект -> фича -> решение -> причина.

Knowledge Graph хранит память как связи:

```text
Расул -> работает над -> GifRS AI Bot
GifRS AI Bot -> нужна фича -> Knowledge Graph Memory
Knowledge Graph Memory -> использует -> SQLite chat history
Knowledge Graph Memory -> использует -> локальные embeddings
Расул -> предпочитает -> локальную приватную память
```

Это позволяет GifRS AI Bot вспоминать не только "похожий текст", но и структуру намерений.

## 3. Источники и выводы из исследований

Мы не копируем готовый GraphRAG один-в-один. Берём идеи, которые подходят личному Telegram bot.

### Microsoft GraphRAG

Источник: https://microsoft.github.io/graphrag/

Полезные идеи:

- разбивать корпус на TextUnits;
- извлекать entities, relationships и claims;
- строить graph communities и summaries;
- использовать разные режимы поиска:
  - Local Search для вопросов про конкретные сущности;
  - Global Search для вопросов про весь корпус;
  - DRIFT Search как баланс локального и глобального поиска.

Что не берём сразу:

- тяжёлый batch GraphRAG pipeline;
- обязательные LLM community reports на всё;
- дорогую полную переиндексацию при каждом изменении.

Почему: GifRS AI Bot должна работать локально и инкрементально, а не как большой enterprise pipeline.

### Graphiti / Zep

Источники:

- https://github.com/getzep/graphiti
- https://help.getzep.com/graphiti/getting-started/welcome
- https://arxiv.org/html/2501.13956v1

Полезные идеи:

- temporal knowledge graph;
- episodes как ground truth и provenance;
- facts/relationships имеют время действия;
- старый факт не обязательно удалять, его можно инвалидировать;
- hybrid retrieval = semantic + keyword + graph traversal;
- node-distance reranking: если запрос про владельца, ближе к node владельца важнее.

Это самый близкий ориентир для GifRS AI Bot.

Что не берём сразу:

- Neo4j/FalkorDB/Kuzu как обязательную внешнюю БД;
- managed Zep;
- сложную ontology через Pydantic models на старте.

Почему: пользователь хочет локально, проект уже на SQLite, и нам важна простота обслуживания.

### HippoRAG

Источник: https://arxiv.org/abs/2405.14831

Полезные идеи:

- память должна уметь multi-hop retrieval;
- Knowledge Graph + vector retrieval лучше связывает новый опыт;
- Personalized PageRank или похожий graph traversal можно использовать для расширения поиска.

Что берём как v2/v3:

- graph expansion от найденных entities;
- PageRank-like reranking по близости к query/focal entity.

### LightRAG

Источник: https://arxiv.org/abs/2410.05779

Полезные идеи:

- dual-level retrieval:
  - low-level: конкретные сущности и отношения;
  - high-level: темы, проекты, большие смыслы;
- graph + vectors вместе решают проблему фрагментированных ответов;
- incremental update важен для постоянно меняющейся памяти.

Это хорошо ложится на GifRS AI Bot:

- low-level: "что я говорил про OpenAI key?";
- high-level: "что мы строим с памятью?";
- incremental: каждое новое сообщение может добавить episode/chunk/fact.

### SQLite FTS5

Источник: https://sqlite.org/fts5.html

Полезные идеи:

- FTS5 встроен в SQLite;
- BM25 подходит для точного поиска по словам;
- FTS нужен рядом с embeddings, потому что векторы часто хуже ищут имена, команды,
  пути файлов, модели, error codes и короткие фразы.

Вывод: GifRS AI Bot должна использовать hybrid retrieval, а не только embeddings.

### Local embeddings

Ориентиры:

- https://sbert.net/
- https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

Полезные идеи:

- embeddings можно считать локально без API key;
- для v1 подойдёт Sentence Transformers или Transformers.js/Python-compatible локальная модель;
- для русского/смешанного RU/EN лучше выбирать multilingual model, а не только англоязычный
  all-MiniLM-L6-v2.

Открытое решение:

- выбрать embedding backend после короткого benchmark на реальных `memory/*.md` и SQL-чате.

Кандидаты:

- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` - компактный multilingual.
- `intfloat/multilingual-e5-small` - сильнее как retrieval model, но требует query/passage prefixes.
- `BAAI/bge-m3` - мощно multilingual, но тяжелее.

## 4. Текущая GifRS AI Bot: куда встраиваемся

Сейчас:

- `src/kaliya/storage.py` хранит SQLite messages и memories.
- `src/kaliya/markdown_memory.py` читает `memory/*.md` и отдаёт почти весь контекст.
- `src/kaliya/memory_decider.py` решает save/no-save для important/idea.
- `src/kaliya/telegram_bot.py` собирает context и вызывает AI backend.
- `src/kaliya/ai.py` формирует prompt для Codex/OpenAI.
- `data/kaliya.sqlite3` уже содержит старые сообщения и memories.
- `memory/*.md` содержит human-editable permanent memory.

Будущее:

- `telegram_bot.py` не должен знать детали graph/vector/FTS.
- Он должен вызывать один high-level сервис памяти:

```python
memory_context = memory_system.context_for_message(
    chat_id=chat.id,
    user_id=user_id,
    text=prompt,
    recent_history=history,
    media_analysis=combined_context,
)
```

И после ответа:

```python
await memory_system.observe_turn(...)
```

## 5. Новая архитектура файлов

### `src/kaliya/memory_schema.py`

Назначение:

- SQL schema для Knowledge Graph памяти;
- миграции;
- версии схемы;
- low-level helpers для создания таблиц.

Почему отдельно:

- `storage.py` уже отвечает за старую БД;
- graph schema будет расти, лучше не превращать `storage.py` в монстра.

### `src/kaliya/knowledge_graph.py`

Назначение:

- сущности;
- связи;
- дедупликация;
- temporal validity;
- provenance;
- graph traversal;
- graph context formatting.

Главные классы:

- `GraphEntity`
- `GraphRelation`
- `GraphEpisode`
- `KnowledgeGraphStore`
- `GraphSearchResult`

### `src/kaliya/memory_index.py`

Назначение:

- читать источники;
- chunking;
- rebuild index;
- incremental index;
- source fingerprints;
- импорт старых SQL chats.

Источники:

- Markdown memory files;
- SQLite `messages`;
- SQLite `memories`;
- media analysis summaries/transcripts, если включим;
- future generated summaries.

### `src/kaliya/vector_memory.py`

Назначение:

- локальная embedding модель;
- нормализация векторов;
- хранение vectors в SQLite как BLOB;
- cosine similarity;
- batch embedding;
- lazy загрузка модели.

Важно:

- на старте не добавлять внешний vector DB;
- если `sqlite-vec` не установлен, делать pure Python scan по векторам;
- позже можно добавить optional sqlite-vec.

### `src/kaliya/memory_retriever.py`

Назначение:

- hybrid retrieval;
- query classification;
- scoring;
- reranking;
- context budget;
- финальная сборка `Relevant memory`.

Компоненты retrieval:

- recent chat turns;
- pinned/core profile facts;
- FTS results;
- vector results;
- graph facts near matched entities;
- episode snippets;
- optional global/project summary.

### `src/kaliya/memory_extractor.py`

Назначение:

- извлекать candidates для entities/relations/facts из user message, assistant answer, media analysis;
- работать через Codex/OpenAI или simple rule-based extractor;
- возвращать JSON строго по schema.

Почему отдельно от `memory_decider.py`:

- decider = сохранить или нет;
- extractor = что именно сохранить в граф.

Можно позже объединить, если станет лишним.

### `src/kaliya/memory_maintenance.py`

Назначение:

- nightly/manual cleanup;
- merge duplicates;
- expire stale relations;
- summarize old episodes;
- rebuild embeddings/FTS;
- graph health checks.

### `src/kaliya/memory_system.py`

Назначение:

- facade для Telegram bot;
- один вход для observe/retrieve/rebuild;
- скрывает graph/index/vector/extractor детали.

Главные методы:

```python
class KaliyaMemorySystem:
    def context_for_message(...)
    async def observe_user_message(...)
    async def observe_assistant_reply(...)
    async def maybe_autosave(...)
    async def rebuild(...)
```

## 6. База данных

Используем тот же SQLite файл `data/kaliya.sqlite3`, чтобы старые разговоры остались на месте.

Новые таблицы добавляем миграцией `schema_version`.

### `schema_meta`

```sql
key text primary key
value text not null
```

Пример:

```text
memory_graph_schema_version = 1
embedding_model = intfloat/multilingual-e5-small
embedding_dim = 384
```

### `memory_sources`

Единый реестр источников.

```sql
id integer primary key autoincrement
source_type text not null
source_key text not null
title text not null default ''
path text
chat_id integer
message_id integer
memory_id integer
created_at text not null
updated_at text not null
fingerprint text not null default ''
metadata_json text not null default '{}'
unique(source_type, source_key)
```

Типы:

- `markdown_file`
- `markdown_section`
- `sqlite_message`
- `sqlite_memory`
- `chat_episode`
- `media_analysis`
- `manual_fact`
- `generated_summary`

### `memory_episodes`

Эпизод = событие, из которого получена память.

```sql
id integer primary key autoincrement
source_id integer not null
episode_type text not null
chat_id integer
user_id integer
role text
body text not null
occurred_at text not null
ingested_at text not null
summary text not null default ''
importance real not null default 0.0
metadata_json text not null default '{}'
foreign key(source_id) references memory_sources(id)
```

Пример episode:

- одно важное user message;
- пара user+assistant как turn;
- summary 20 старых сообщений;
- memory/ideas.md section;
- transcript от voice/video.

### `memory_chunks`

Текстовые куски для FTS/vector retrieval.

```sql
id integer primary key autoincrement
source_id integer not null
episode_id integer
chunk_type text not null
title text not null default ''
text text not null
token_estimate integer not null default 0
created_at text not null
updated_at text not null
fingerprint text not null
metadata_json text not null default '{}'
foreign key(source_id) references memory_sources(id)
foreign key(episode_id) references memory_episodes(id)
```

Типы chunk:

- `profile`
- `project`
- `idea`
- `important`
- `conversation`
- `message`
- `episode_summary`
- `media_transcript`
- `media_ocr`

### `memory_chunks_fts`

FTS5 virtual table:

```sql
create virtual table memory_chunks_fts using fts5(
    title,
    text,
    source_type,
    content='memory_chunks',
    content_rowid='id'
);
```

Нужны triggers на insert/update/delete или ручная синхронизация.

### `memory_embeddings`

```sql
chunk_id integer primary key
model text not null
dim integer not null
vector_blob blob not null
norm real not null
created_at text not null
foreign key(chunk_id) references memory_chunks(id) on delete cascade
```

Вектор хранить как float32 little-endian.

Pure Python search:

- загрузить candidate vectors;
- cosine similarity;
- top-k.

Оптимизация:

- сначала FTS или recent-source filter, потом vector rerank;
- для полного vector top-k на маленькой памяти можно scan;
- если станет много, добавить sqlite-vec optional.

### `memory_entities`

```sql
id integer primary key autoincrement
canonical_name text not null
entity_type text not null
summary text not null default ''
aliases_json text not null default '[]'
created_at text not null
updated_at text not null
confidence real not null default 0.8
metadata_json text not null default '{}'
unique(canonical_name, entity_type)
```

Типы entity:

- `person`
- `assistant`
- `project`
- `feature`
- `preference`
- `task`
- `decision`
- `file`
- `technology`
- `topic`
- `place`
- `unknown`

Для пользователя:

```text
Расул / владелец / пользователь -> person
GifRS AI Bot / Калия -> assistant/project depending on context
```

### `memory_entity_aliases`

```sql
id integer primary key autoincrement
entity_id integer not null
alias text not null
normalized_alias text not null
source_id integer
created_at text not null
unique(entity_id, normalized_alias)
foreign key(entity_id) references memory_entities(id) on delete cascade
```

Нужно для:

- Расул / Rasul / пользователь / владелец;
- GifRS AI Bot / Калия / бот / ассистентка.

### `memory_relations`

```sql
id integer primary key autoincrement
source_entity_id integer not null
relation_type text not null
target_entity_id integer not null
fact_text text not null
source_id integer
episode_id integer
valid_from text
valid_to text
created_at text not null
updated_at text not null
confidence real not null default 0.8
status text not null default 'active'
metadata_json text not null default '{}'
unique(source_entity_id, relation_type, target_entity_id, fact_text)
foreign key(source_entity_id) references memory_entities(id)
foreign key(target_entity_id) references memory_entities(id)
foreign key(source_id) references memory_sources(id)
foreign key(episode_id) references memory_episodes(id)
```

Status:

- `active`
- `superseded`
- `rejected`
- `uncertain`

Relation types v1:

- `is`
- `has_name`
- `prefers`
- `dislikes`
- `works_on`
- `wants`
- `asked_for`
- `decided`
- `uses`
- `depends_on`
- `created`
- `mentioned`
- `related_to`
- `should`
- `should_not`

### `memory_entity_mentions`

```sql
id integer primary key autoincrement
entity_id integer not null
source_id integer not null
episode_id integer
chunk_id integer
mention_text text not null
created_at text not null
foreign key(entity_id) references memory_entities(id)
```

Нужно для provenance и graph traversal.

### `memory_relation_evidence`

```sql
id integer primary key autoincrement
relation_id integer not null
source_id integer not null
episode_id integer
chunk_id integer
quote text not null default ''
created_at text not null
foreign key(relation_id) references memory_relations(id)
```

Правило: любой graph fact должен иметь evidence/source.

### `memory_retrieval_log`

```sql
id integer primary key autoincrement
chat_id integer
query text not null
selected_context_json text not null
created_at text not null
metadata_json text not null default '{}'
```

Нужно для debug: почему Калия вспомнила именно это.

## 7. Chunking стратегия

Markdown:

- `persona.md`:
  - не дробить агрессивно;
  - core persona всегда включать отдельным context блоком;
  - chunks использовать для поиска только если вопрос про стиль.
- `user.md`:
  - profile facts как pinned chunks;
  - важные факты почти всегда доступны.
- `projects.md`:
  - дробить по `##`;
  - каждый проект как chunk/topic.
- `conversation.md`:
  - дробить по секциям и датам.
- `important.md`, `ideas.md`:
  - каждый `## #id title` как отдельный chunk.

SQLite messages:

- не индексировать каждое мелкое "ок", "да", "понял" как отдельный важный факт;
- raw messages сохранить как source/episode, потому что "всё старое должно остаться";
- для retrieval:
  - значимые сообщения индексировать как chunks;
  - короткий шум оставить доступным через raw source, но не продвигать в top-k;
  - старые разговоры группировать в episode summaries.

Turn chunks:

- полезнее индексировать пары/окна:

```text
User: ...
Assistant: ...
```

или окно 3-6 сообщений, если тема одна.

Media:

- transcript и OCR индексировать как chunks;
- raw media files не трогать;
- source path хранить, но не отправлять в prompt без нужды;
- если transcript длинный, делать summary + searchable transcript chunks.

## 8. Как сохранить все старые разговоры

Требование: старые разговоры должны остаться.

Решение:

1. Ничего не удалять из существующих `messages` и `memories`.
2. Добавить новые index/graph таблицы рядом.
3. Сделать команду rebuild/import:

```bash
kaliya-memory rebuild --include-markdown --include-sqlite --include-media
```

или Telegram owner command:

```text
/memory rebuild
```

4. Rebuild проходит по старым данным:
   - создаёт `memory_sources` для каждого сообщения/memory/markdown section;
   - создаёт episodes;
   - создаёт chunks;
   - считает FTS;
   - считает embeddings;
   - извлекает graph facts для значимых данных;
   - сохраняет fingerprints, чтобы повторный rebuild не дублировал.

5. Для очень старых/шумных сообщений:
   - raw source остаётся;
   - chunk может не создаваться, если сообщение короткое и неважное;
   - если пользователь потом спросит "найди старый чат", можно искать по raw messages.

6. Нужен dry-run:

```text
Найдено 1800 сообщений.
Будет создано примерно 430 chunks, 80 entities, 120 relations.
Модель embeddings: ...
Оценочное время: ...
```

## 9. Retrieval pipeline

### Вход

- current user text;
- chat_id;
- user_id;
- recent chat turns;
- optional media/link analysis;
- mode:
  - normal answer;
  - direct workspace;
  - memory command;
  - explicit recall question.

### Query analysis

Определить:

- вопрос про пользователя?
- вопрос про проект?
- вопрос "что мы обсуждали"?
- вопрос про конкретный файл/ошибку/ссылку?
- это просьба сохранить память?
- нужны ли global summaries?

Признаки:

- "что ты помнишь обо мне";
- "что мы хотели";
- "какой план";
- "помнишь";
- "тот разговор";
- "по проекту";
- "про Калию";
- имена entities.

### Retrieval layers

Layer 0: Core pinned context

- persona essentials;
- user identity/preferences;
- active project if known;
- explicit safety rules.

Layer 1: Recent history

- последние N сообщений из текущего чата;
- уже есть в `MemoryStore.recent_chat_turns`, но потом можно перенести в memory system.

Layer 2: FTS/BM25

- exact terms;
- paths;
- commands;
- model names;
- names;
- short phrases.

Layer 3: Vector search

- semantic match;
- "то, что мы обсуждали";
- paraphrases.

Layer 4: Graph entity search

- detect entities from query;
- match aliases;
- get direct relations;
- get 1-hop neighbors;
- optionally 2-hop for project/plan questions.

Layer 5: Episode retrieval

- if graph relation found, pull evidence chunks/episodes;
- if query asks "когда/где", include timestamps.

Layer 6: Summary/global

- if query is global:
  - use project summaries;
  - use entity summaries;
  - use graph communities later.

### Scoring

Final score:

```text
score =
  0.30 * vector_score
+ 0.25 * fts_score
+ 0.20 * graph_score
+ 0.10 * recency_score
+ 0.10 * importance_score
+ 0.05 * source_priority
```

Tune later by tests.

Source priority:

- user.md profile facts > explicit important > graph facts with evidence > project.md >
  recent chat > old chat > low-confidence auto memory.

### Context assembly

Budget:

- normal answer: 2k-5k chars memory context;
- technical/project answer: 6k-10k chars;
- explicit memory query: can be larger;
- direct workspace: keep focused to avoid prompt bloat.

Format:

```text
Relevant memory:

Core profile:
- [user.md] ...

Graph facts:
- [relation #12, confidence 0.93, source chat 2026-06-14] Расул wants Knowledge Graph Memory for GifRS AI Bot.

Relevant episodes:
- [chat 2026-06-14] ...

Relevant project notes:
- [projects.md] ...
```

Rules:

- always include source labels;
- never claim unsupported memory;
- if confidence low, say "похоже";
- avoid dumping private raw transcripts unless needed.

## 10. Auto-save / auto-linking

Пользователь хочет, чтобы GifRS AI Bot сама сохраняла.

Но нельзя сохранять всё подряд.

### Save immediately

- "запомни";
- "важно";
- "идея";
- "меня зовут";
- "зови меня";
- clear preference:
  - "мне нравится";
  - "я хочу";
  - "делай так";
  - "не делай так";
- project decision:
  - "решили";
  - "будем делать";
  - "оставь так";
  - "потом надо".

### Save with AI decision

- длинный проектный разговор;
- планирование;
- обсуждение архитектуры;
- медиа/link с важным смыслом;
- повторяющаяся preference.

### Do not save

- приветствия;
- односложные реакции;
- эмоции момента без долгосрочного значения;
- sensitive data;
- полные токены/пароли/cookies;
- случайные шутки, если они не preference.

### Low-confidence mode

Для сомнительных фактов:

```text
memory_relations.status = 'uncertain'
```

GifRS AI Bot может использовать их осторожно:

- не как твёрдый факт;
- только если есть несколько evidence;
- или проигнорировать при retrieval.

Решение v1:

- autosave полностью автоматический;
- отдельный pending-confirm flow не строить в первом срезе;
- high-confidence facts сохранять как `active`;
- medium/low-confidence facts либо сохранять как `uncertain`, либо пропускать по threshold.

### Auto-linking

После каждого save:

- найти entities;
- normalise aliases;
- создать relation;
- связать relation с episode;
- обновить summary entity.

Пример:

Сообщение:

```text
хочу чтобы память была локальная и векторная
```

Entities:

- Расул/person
- GifRS AI Bot/project
- Memory System/feature
- Local Vector Embeddings/technology

Relations:

- Расул -> wants -> Local Vector Memory
- GifRS AI Bot -> should_use -> Local Vector Embeddings
- Memory System -> part_of -> GifRS AI Bot

## 11. Entity extraction

### v1 rule-based + LLM-assisted

Rule-based:

- имена;
- file paths;
- commands;
- explicit memory markers;
- known project names;
- known entities aliases.

LLM-assisted:

- extract entities/relations from important turns;
- output strict JSON;
- never include secrets;
- confidence for each fact;
- evidence quote.

Schema:

```json
{
  "entities": [
    {
      "name": "GifRS AI Bot",
      "type": "project",
      "aliases": ["Калия"],
      "confidence": 0.95
    }
  ],
  "relations": [
    {
      "source": "Расул",
      "type": "wants",
      "target": "Knowledge Graph Memory",
      "fact": "Расул хочет начать память GifRS AI Bot с Knowledge Graph.",
      "confidence": 0.9,
      "valid_from": "2026-06-14",
      "evidence": "так мне она понравилос давай всё ж начнём с Knowledge Graph"
    }
  ],
  "should_save": true,
  "reason": "project architecture decision"
}
```

### Deduplication

Проблемы:

- "Калия", "GifRS AI Bot", "бот", "помощница" могут быть одной или разными сущностями.
- "Расул", "пользователь", "владелец" часто одно и то же.
- "память", "RAG", "Knowledge Graph Memory" могут быть разные уровни одной системы.

Решение:

- normalized name;
- aliases;
- entity type;
- existing-entity candidate search through FTS + vector;
- LLM duplicate decision for uncertain cases;
- confidence threshold:
  - >= 0.85 merge automatically;
  - 0.60-0.85 mark possible duplicate;
  - < 0.60 create new or ignore.

## 12. Temporal memory

Проблема: факты меняются.

Пример:

```text
раньше: "GifRS AI Bot отвечает слишком много"
потом: "сделай короче"
```

Нужно не удалять историю, а обновлять active relation.

Правила:

- у relation есть `valid_from`, `valid_to`, `status`;
- новый факт может supersede старый;
- old relation остаётся как historical evidence;
- retrieval по умолчанию берёт active;
- если пользователь спрашивает "раньше что было?", можно показать historical.

Пример:

```text
Расул -> prefers -> shorter copyable replies
valid_from=2026-06-08
status=active
```

## 13. Summaries

Нужны три уровня summary:

### Entity summary

На entity:

```text
GifRS AI Bot: личная Telegram AI помощница с Codex, медиа-анализом, Markdown/SQLite памятью.
```

Обновляется после важных новых relations.

### Episode summary

На длинный разговор:

```text
2026-06-14: обсуждали переход памяти GifRS AI Bot к Knowledge Graph, локальным embeddings и auto-save.
```

### Project/global summary

На тему/проект:

```text
Memory upgrade: планируется Knowledge Graph first architecture with SQLite, FTS5, local vectors.
```

Это аналог лёгких community reports, без тяжёлого Microsoft GraphRAG batch.

## 14. Commands

Новые Telegram commands:

### `/memory search текст`

Показать, что находится в памяти.

### `/memory graph текст`

Показать найденные entities/relations.

Решение v1:

- не делали эту Telegram-команду в самом первом рабочем срезе;
- сначала реализовали graph storage/retrieval;
- команда добавлена после базовых `/memory search`, `/memory stats`, `/memory rebuild`.

### `/memory stats`

Показать:

- chunks;
- entities;
- relations;
- embeddings status;
- unindexed sources;
- last rebuild.

### `/memory rebuild`

Пересобрать index/graph.

Нужен confirm, потому что может занять время.

### `/memory forget текст`

Status: first id-based soft forget and safe topic candidate review implemented locally,
not pushed.

Удалить/деактивировать память по теме.

Важно:

- не физически удалять сразу - done;
- сначала mark rejected/superseded - relation and legacy memory `rejected` done;
- text/topic mode must be preview-first - done;
- для hard delete нужен отдельный confirm.

Implemented forms:

- `/memory forget #id` marks legacy saved memory as `rejected`;
- `/memory forget relation id` marks graph relation as `rejected`;
- `/memory forget topic text` lists matching active relation candidates with evidence and
  suggested inspect/forget actions, without mutating memory.

Still pending:

- source/chunk/entity scoped forget with clear semantics;
- hard delete confirm flow.

### `/memory inspect #id`

Status: implemented locally, not pushed.

Показать source/evidence для memory item.

Supported forms:

- `/memory inspect #id` for saved legacy memories;
- `/memory inspect memory id`;
- `/memory inspect message id`;
- `/memory inspect source id`;
- `/memory inspect episode id`;
- `/memory inspect chunk id`;
- `/memory inspect entity id`;
- `/memory inspect relation id`.

Inspect output uses short excerpts and obvious secret redaction for token/password/API-key/cookie
patterns.

### `/memory confirm`

Status: first relation confirm implemented locally, not pushed.

Подтвердить pending uncertain memory.

Решение v1:

- full pending-confirm flow не строить как обязательный режим;
- autosave работает полностью автоматически;
- mid-confidence facts сохраняются как `uncertain`;
- `/memory review` показывает uncertain relations;
- `/memory confirm relation id` переводит relation в `active`;
- `/memory forget relation id` отклоняет relation как `rejected`;
- GifRS AI Bot не должна спрашивать подтверждение на каждый сомнительный факт.

### `/memory export graph`

Экспортировать Knowledge Graph для визуального просмотра.

Решение v1:

- заложить сразу;
- минимум: JSON export;
- желательно: Graphviz `.dot` export;
- HTML visual graph можно добавить после JSON/DOT, если не раздует первый релиз.


## 15. Конфиг

Новые env vars:

```env
KALIYA_KG_MEMORY_ENABLED=true
KALIYA_KG_AUTO_SAVE_ENABLED=true
KALIYA_KG_INDEX_SQLITE_MESSAGES=true
KALIYA_KG_INDEX_MARKDOWN=true
KALIYA_KG_INDEX_MEDIA_ANALYSIS=false
KALIYA_KG_MAX_CONTEXT_CHARS=8000
KALIYA_KG_RETRIEVAL_TOP_K=12
KALIYA_KG_GRAPH_HOPS=2
KALIYA_KG_MIN_AUTOSAVE_CONFIDENCE=0.75
KALIYA_KG_UNCERTAIN_CONFIDENCE=0.55
KALIYA_KG_EMBEDDINGS_ENABLED=true
KALIYA_KG_EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
KALIYA_KG_EMBEDDING_DEVICE=cpu
KALIYA_KG_EMBEDDING_BATCH_SIZE=16
KALIYA_KG_MODEL_CACHE_DIR=data/models
KALIYA_KG_EMBEDDING_AUTO_DOWNLOAD=true
KALIYA_VECTOR_SEARCH_BACKEND=python
```

Confirmed decisions:

- модель embeddings для v1: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`;
- cache dir: `data/models`;
- скачивание модели при первом rebuild/start разрешено автоматически;
- v1 индексирует Markdown + SQLite text chats + SQLite saved memories;
- media transcripts/OCR добавляются после проверки качества text memory.
- autosave полностью автоматический;
- `/memory graph` не входит в самый первый рабочий срез, но graph storage/retrieval входит;
- visual graph export заложить сразу, минимум JSON, желательно DOT;
- phases не пушить автоматически сразу после каждого этапа.

## 16. Safety / privacy rules

### Secrets

Не индексировать:

- `.env`;
- keys/certs;
- cookies;
- tokens;
- full auth logs;
- private key-like text.

Если секрет попал в чат:

- store raw message because old chat history already stores it;
- do not create memory chunk;
- do not create embedding;
- do not put in prompt;
- mark source metadata `contains_sensitive=true`.

### Runtime data

После safety patch direct workspace уже исключает `data/`.

Для memory indexing:

- data is local and allowed;
- но media files themselves не embed;
- embed only transcript/OCR/summary;
- keep source path as metadata;
- secret-like text is kept as source/episode audit data but skipped as retrievable chunks - done.

### Prompt leak control

Before final memory context:

- redact secrets;
- limit raw quotes;
- include source but not full private dumps;
- do not include low-confidence sensitive facts;
- KG LLM extraction prompt redacts secret-like values before sending - done;
- retrieved memory context redacts obvious secrets before prompt injection - done.

### User control

Владелец должен иметь команды:

- search;
- inspect;
- forget;
- rebuild;
- stats.

## 17. Главные проблемы Knowledge Graph и как решаем

### 1. Entity duplication

Проблема:

- одна сущность под разными именами.

Решение:

- aliases;
- normalized names;
- candidate duplicate search;
- confidence merge;
- manual inspect/merge later.

### 2. Wrong relation extraction

Проблема:

- LLM может вытащить связь, которой нет.

Решение:

- relation requires evidence quote;
- confidence;
- strict JSON;
- save only durable facts;
- uncertain status;
- tests with negative examples.

### 3. Stale facts

Проблема:

- старое preference конфликтует с новым.

Решение:

- valid_from/valid_to;
- superseded status;
- active-first retrieval;
- conflict resolver.

### 4. Memory bloat

Проблема:

- всё сохраняется и поиск захламляется.

Решение:

- importance score;
- noise filters;
- summaries for old chat windows;
- top-k and context budget;
- maintenance cleanup.

### 5. Over-personalization

Проблема:

- GifRS AI Bot начинает приплетать память в каждый ответ.

Решение:

- retrieval relevance threshold;
- "use memory only when helpful";
- no repeated user name rule stays;
- memory context only if query needs it or high relevance.

### 6. Privacy leakage

Проблема:

- old chats/media may include private data.

Решение:

- local embeddings only;
- local SQLite only;
- redaction before prompt;
- no remote embeddings by default;
- source-sensitive flags.

### 7. Slow indexing

Проблема:

- локальная модель и old chats могут долго индексироваться.

Решение:

- incremental indexing;
- fingerprints;
- batch embeddings;
- background/manual rebuild;
- progress logging.

### 8. Bad Russian retrieval

Проблема:

- English-only embeddings хуже для RU.

Решение:

- multilingual embedding model;
- FTS alongside vectors;
- test set на реальных русских запросах.

### 9. Graph overengineering

Проблема:

- можно утонуть в онтологии.

Решение:

- start with small entity/relation type list;
- store generic `related_to` for uncertain;
- expand only when needed.

### 10. Old chat import duplicates Markdown memories

Проблема:

- одна идея есть и в SQL, и в `memory/ideas.md`.

Решение:

- source fingerprints;
- relation dedup;
- evidence can have multiple sources;
- same fact, multiple evidence entries.

## 18. Реализация по этапам

### Phase 0: Planning and audit

Status: current.

Tasks:

- write this plan;
- confirm architecture with owner;
- confirm embedding model/cache;
- confirm auto-download policy;
- confirm media indexing scope.

No code except planning docs.

### Phase 1: Schema foundation

Status: implemented locally, not pushed.

Files:

- `src/kaliya/memory_schema.py`
- `tests/test_memory_schema.py`
- maybe modify `src/kaliya/storage.py`

Tasks:

- add schema versioning;
- add graph/index tables;
- add FTS5 table;
- no retrieval yet;
- migration must preserve existing messages.

Tests:

- migration on empty DB;
- migration on DB with old messages;
- idempotent migration;
- FTS table available.

### Phase 2: Source import and chunking

Status: implemented locally, not pushed.

Files:

- `src/kaliya/memory_index.py`
- `tests/test_memory_index.py`

Tasks:

- import Markdown;
- import SQLite memories;
- import SQLite messages;
- create sources, episodes, chunks;
- fingerprints;
- no entity extraction yet;
- skip secret-like retrievable chunks while keeping local source/episode audit records - done.

Tests:

- no duplicate import on rerun;
- markdown headings split correctly;
- old messages preserved;
- short noise filtered from chunks but source still exists.

### Phase 3: Local embeddings

Status: implemented locally and wired into Telegram behind flags, not pushed.

Files:

- `src/kaliya/vector_memory.py`
- `src/kaliya/config.py`
- `src/kaliya/telegram_bot.py`
- `tests/test_vector_memory.py`
- `tests/test_config.py`
- `tests/test_telegram_bot.py`
- config additions

Tasks:

- embedding backend interface;
- fake deterministic embedding for tests;
- local real backend optional;
- vector BLOB storage;
- cosine search;
- automatic model download is allowed because owner confirmed it;
- lazy-load Sentence Transformers backend only when embeddings flag or command requires it;
- cache local models under `data/models/`;
- `/memory rebuild embeddings` can force vector rebuild.

Tests:

- vector encode/store/search;
- model mismatch triggers re-embed;
- disabled embeddings falls back to FTS;
- autosave can embed newly observed chunks when embeddings are enabled.

### Phase 4: Knowledge Graph store

Status: implemented locally, not pushed.

Files:

- `src/kaliya/knowledge_graph.py`
- `tests/test_knowledge_graph.py`

Tasks:

- create/update entities;
- aliases;
- relations;
- evidence;
- temporal status;
- graph traversal.

Tests:

- entity dedup by alias;
- relation evidence required;
- supersede relation;
- 1-hop/2-hop retrieval.

### Phase 5: Extractor and auto-save

Status: rule-based foundation, first Telegram autosave hook, and first LLM-assisted
extraction implementation are done locally, not pushed.

Files:

- `src/kaliya/memory_extractor.py`
- `src/kaliya/memory_system.py`
- `src/kaliya/telegram_bot.py`
- tests

Tasks:

- strict JSON extraction prompts - done;
- rule-based extraction for explicit facts - done;
- AI-assisted extraction for project conversations - done behind
  `KALIYA_KG_LLM_EXTRACTION_ENABLED`;
- confidence thresholds - done;
- uncertain mode - done for mid-confidence facts.
- secret-like text rejection at LLM prompt + parser heuristic level - done;

Tests:

- "меня зовут X" creates profile relation;
- "запомни" saves;
- casual chatter ignored by rule layer unless LLM flag extracts a durable fact;
- weak LLM facts filtered or marked uncertain;
- LLM parser handles fenced JSON;
- LLM autosave merges with rule-based extraction.

Still pending:

- conflict-aware supersede old relation;
- extractor quality evaluation dataset;

### Phase 6: Hybrid retriever

Status: implemented locally, not pushed.

Files:

- `src/kaliya/memory_retriever.py`
- `tests/test_memory_retriever.py`

Tasks:

- FTS search;
- vector search;
- graph search;
- score fusion;
- context budget;
- source formatting.
- redaction of obvious secrets in formatted context - done.

Tests:

- asks about project -> project graph facts returned;
- asks about user -> profile facts returned;
- exact file path -> FTS wins;
- semantic paraphrase -> vector wins;
- graph hop connects old conversations.

### Phase 7: Memory system facade

Status: foundation and first Telegram integration implemented locally, not pushed.

Files:

- `src/kaliya/memory_system.py`
- update `telegram_bot.py`
- update `ai.py` only if prompt format changes

Tasks:

- replace `_memory_context()` with KG memory context when enabled - done;
- observe messages/replies - first normal text/media autosave hook done;
- embed observed chunks when `KALIYA_KG_EMBEDDINGS_ENABLED=true` - done;
- preserve old Markdown fallback - done;
- feature flag - done with `KALIYA_KG_MEMORY_ENABLED` and `KALIYA_KG_AUTO_SAVE_ENABLED`.

Tests:

- KG disabled = old behavior;
- KG enabled = relevant context;
- autosave hook records Telegram observations;
- no crash if embeddings unavailable.

### Phase 8: Commands

Status: first owner commands implemented locally, not pushed. `/memory graph`,
`/memory inspect`, `/memory review`, `/memory confirm`, `/memory maintenance`, and
safe `/memory forget` flows are implemented.

Files:

- `telegram_bot.py`
- maybe `memory_commands.py`
- tests

Commands:

- `/memory search`
- `/memory graph`
- `/memory stats`
- `/memory rebuild`
- `/memory forget`
- `/memory inspect`
- `/memory review`
- `/memory confirm`
- `/memory maintenance`
- `/memory export graph`

Tests:

- owner-only command behavior follows existing auth;
- rebuild starts only after confirmation if expensive;
- inspect shows source/evidence without secrets.
- graph export returns JSON/DOT without secrets.

### Phase 9: Maintenance

Status: first read-only health report implemented locally, not pushed.

Files:

- `src/kaliya/memory_maintenance.py`
- tests

Tasks:

- detect duplicate aliases - done;
- detect duplicate relation groups - done;
- detect relations without evidence - done;
- detect chunks without embeddings - done;
- detect sources without chunks - done;
- detect uncertain facts for review - done;
- expose `/memory maintenance` read-only command - done;
- merge duplicates - pending;
- rebuild summaries - pending;
- stale relation resolver - pending;
- orphan cleanup - pending;
- export/debug - partially done via report and JSON/DOT export.

### Phase 10: Evaluation

Status: first synthetic evaluation test implemented locally, not pushed.

Create memory test dataset from synthetic conversations, not private data.

Evaluation questions:

- "как меня зовут?"
- "что я хочу сделать с памятью Калии?"
- "какие решения мы приняли по embeddings?"
- "что мы обсуждали про direct workspace data?"
- "какой проект сейчас главный?"
- "что я просил не делать?"

Metrics:

- source included?
- correct answer?
- stale fact avoided?
- irrelevant memory avoided?
- no secrets leaked?

## 19. Integration with current prompts

Current prompt receives:

- system prompt;
- Markdown memory context;
- recent history;
- user message.

New prompt should receive:

```text
Permanent memory:
Core persona/profile:
...

Relevant graph facts:
...

Relevant memories:
...

Recent messages:
...

Current user message:
...
```

Important:

- `persona.md` remains stable style layer;
- graph memory should not override safety rules;
- user facts from graph can update `memory/user.md` or coexist.

Open decision:

- Should graph become source of truth and Markdown export be generated?
- Or Markdown remains human-editable source and graph is index?

Recommended v1:

- Markdown remains human-editable source;
- graph is index + extracted structured memory;
- explicit profile changes also update Markdown to keep old behavior.

## 20. Backward compatibility

Must preserve:

- `/memory`, `/remember`, `/idea`, `/important`;
- existing SQLite schema;
- existing Markdown files;
- current tests;
- direct workspace safety;
- image generation/media analysis.

KG memory behind feature flag:

```text
KALIYA_KG_MEMORY_ENABLED=false by default during development
```

Then enable after tests.

## 21. Files not to touch without reason

- `.env` secrets;
- old `memory/*.md` content except explicit owner request;
- `data/media/*` raw files;
- `data/analysis/*` raw files;
- generated images unless testing generation.

## 22. Owner decisions before implementation

Confirmed on 2026-06-14:

- локальную embedding model хранить в `data/models/`;
- разрешить automatic download модели при первом rebuild/start, если её ещё нет;
- v1 индексирует `memory/*.md`, SQLite text chats и SQLite saved memories;
- media transcripts/OCR не индексировать в v1, добавить отдельным этапом после проверки качества;
- стартовая embedding model: `intfloat/multilingual-e5-small`.
- autosave полностью автоматический;
- `/memory graph` команду не делать в самом первом рабочем срезе;
- visual graph export делать сразу, минимум JSON и желательно DOT;
- не пушить каждый phase автоматически; пушить после согласования/стабильного куска.

Still open:

- выбрать точный формат visual export v1:
  - только JSON;
  - JSON + DOT;
  - JSON + DOT + HTML.

## 23. Recommended answers

Моя рекомендация:

- embedding model cache: `data/models/`, потому что это локальная память проекта;
- auto-download: enabled, owner confirmed;
- v1 index scope: Markdown + SQLite messages + SQLite memories; media transcripts после;
- auto-save: fully automatic, owner confirmed;
- commands in v1: `/memory search`, `/memory stats`, `/memory rebuild`;
- graph visualization: include export immediately, minimum JSON and preferably DOT;
- commits: keep local until owner asks to push or stable slice is ready.

## 24. Первый реальный технический шаг после утверждения

Сделать Phase 1:

- schema migration;
- tables;
- FTS5 table;
- idempotent tests;
- no behavior change in Telegram.

Почему так:

- безопасно;
- не ломает ответы;
- не требует embeddings model;
- создаёт фундамент для старых разговоров.

## 25. Definition of Done для всей системы

GifRS AI Bot считается обновлённой, когда:

- старые SQLite messages импортируются без удаления;
- Markdown memory индексируется;
- graph entities/relations создаются и имеют evidence;
- vector search работает локально;
- FTS search работает;
- hybrid retriever возвращает релевантную память;
- GifRS AI Bot может сама сохранить важный факт;
- GifRS AI Bot может связать разговоры по проекту;
- есть команды inspect/search/stats/rebuild;
- есть тесты на privacy, stale facts, duplicates, old chat import;
- `PROJECT.md` и `README.md` обновлены; исходный `PROJECT_HISTORY.md` в эту копию не перенесён;
- все тесты и ruff зелёные.
