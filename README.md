# Qwen, locally

A first-principles, **offline** guide to local Qwen models, in four parts: **run** one on a Mac, Linux or Windows PC; **build on it** with retrieval and memory shared between agents; **fine-tune** it with LoRA; and **understand abliteration**, what it costs and what you take on. No paid API anywhere.

Read it at **[lovespark.love/qwen-guide](https://lovespark.love/qwen-guide/)**, or download the repo and open **`index.html`** in any browser. It's one self-contained file: fonts and the mascot are inlined, it makes no network requests, and nothing leaves your machine. Prefer plain text? [`source/qwen-guide.md`](source/qwen-guide.md) has the same content.

It absorbed the earlier **Qwen Local** guide (a 16 GB Mac build companion) in October 2026: its retrieval, vector-store, shared-memory and hardening material is now Part 2, and its three calculators live on here.

## What's in it

**Part 1 — Run Qwen locally.** What a local model actually is. Whether local suits your use case, and how Qwen compares with Gemma, gpt-oss, Ministral, Granite and Llama. Which Qwen for which machine, from Qwen3.5 on 8–16 GB to **Qwen4-35B-A3B**, the newest Qwen (Dec 2026), on a 24 GB card or Mac with its lookup table on SSD. What Hugging Face is and how to use it: model cards, file formats, the `hf` command, licenses. Installing Ollama on all three platforms, GPU requirements, first run, thinking mode, other runtimes, using the model from code, and keeping it on your machine. A decode-speed calculator. A **Qwen4 first look**: technical breakdown, what fits where, why it is more accessible, and the first independent score; our own tests are still running.

**Part 2 — Build on it.** Embeddings and rerankers, retrieval over your own notes (RAG) and the upgrades past naive top-k, a Qdrant vector store, memory shared between agents over MCP, the security record and hardening, routing work across a local box, a GPU machine and a hosted model, and a week-by-week build order. A 16 GB budget calculator and a compounding-reliability calculator.

**Part 3 — Fine-tune.** When fine-tuning is the right tool. An interactive single-weight trainer, a LoRA parameter counter and a weight-storage calculator. What fits in 8 to 32 GB. A decide-first checklist, a dataset checklist, the Mac path (`mlx-lm`) and the NVIDIA path (Unsloth, with export to Ollama), honest evaluation, serving, and a quiz.

**Part 4 — Abliteration.** How refusal removal works, what later research found, the measured capability cost, a full responsibility-and-safety section with a decision check, the three local routes (published models, Heretic, by hand), and how to evaluate the result.

Each part ends with a **Learn more** list. A **Reference** section has a free learning path, **papers worth reading** with prompts for having your agent read them and find new ones, troubleshooting, sources and caveats. Every command and number was checked against a primary source between **October and December 2026** (versions, the model landscape and Qwen4 on 2026-12-05); anything that isn't is labelled *secondary* or *untested*.

## Editing

`source/qwen-guide.md` is the source of truth. `index.html` is generated from it:

```bash
python3 scripts/build.py      # regenerate index.html
node scripts/verify.mjs       # build freshness, widget math, anchors, no network, no personal paths
python3 -I scripts/check_papers.py   # needs network: every reading-list link matches its arXiv title
```

Parts, sections and widgets are placed with HTML comments inside the Markdown (`<!-- part ... -->`, `<!-- section ... -->`, `<!-- widget:name -->`), so the file still reads cleanly on GitHub. Widgets, styles (`template/style.css`), the bundled font and the page script are in `template/`.

## Design and accessibility

The page uses an editorial layout modelled on the Raw Thought reader: flat paper, hairline rules, a reading column and a contents rail that shows the four parts as numbered cards, opening the one you are reading. The **Change Font & Theme** menu has five themes, four Korean themes and three reading fonts. The default, **Basalt**, matches lovespark.love: carved stone and ember gold, Cinzel headings, Cormorant Garamond body, DM Mono labels (Sans or OpenDyslexic still switch the body). The others are Bubblegum, Retro Pink, Dark Noir and Beige Paper, plus the four **Korean** themes from the [papers archive](https://lovespark.love/papers/) (originally the LoveSpark Retro Cursor popup): Seoul Y2K 서울, Gingham Sticker 깅엄, Holo Mochi 모찌 and Neon Usagi 네온, each with its own background and card style. The build refuses any Korean theme whose text falls below 4.8:1 against anything it can sit on, gradient stops included. **Serif** and **Sans** use system fonts. **OpenDyslexic**, Cinzel, Cormorant Garamond and DM Mono are bundled in the file. Every theme's text colours pass WCAG AA, at 4.8:1 or better. The page supports full keyboard navigation, shows visible focus rings, honours `prefers-reduced-motion`, and uses ARIA live regions on the calculators. It works down to 320 px.

## License

MITNC-1.0. Qwen model weights (Qwen3.5, Qwen3.8-27B, Qwen4-35B-A3B) are Apache-2.0 and are not included here.

100% local · no paid API · made for neurodivergent builders 🐺
