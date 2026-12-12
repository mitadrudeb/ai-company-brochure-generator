# AI Company Brochure Generator

Enter a company website and get a short brochure in Markdown, written from the text of that website.

## Overview

Writing a first company brochure means reading several web pages and pulling out the facts. This app does that step: it reads the homepage, lets a language model pick the most useful pages on the same site, and writes a brochure that is streamed into a Gradio web interface. The reader can choose an audience: general readers (`professional`), `investors` or `recruits`.

I built it to compare two ways of doing the same job with the same pipeline:

- **Open-source models:** locally with Ollama, on a Colab GPU with Hugging Face Transformers, or hosted through Hugging Face Inference Providers.
- **A frontier model:** through the OpenAI API.

### Sample output

Start of a brochure written by the OpenAI approach from the public website of Blue Bottle Coffee. This project is not connected to the company, and the text is model output, not official company material.

> **Blue Bottle Coffee**
>
> *Blue Bottle Coffee sources, roasts, and brews distinctive coffees, and serves them through cafés and at-home offerings with care and precision.*
>
> **About**
>
> Blue Bottle Coffee began in Oakland, California, where founder James Freeman sold roasted coffee beans from a cart at the Old Oakland Farmers Market. The company has since grown into a community of cafés around the world.

[Read the full brochure](examples/bluebottlecoffee_openai.md). More samples are in [`examples/`](examples/).

## How it works

```mermaid
flowchart TD
    A[Website address] --> B[Check and clean the address]
    B --> C[Read the homepage]
    C --> D[LLM chooses useful links]
    D -- no usable answer --> E[Keyword fallback]
    D --> F[Fetch the chosen pages]
    E --> F
    F --> G[Remove repeated lines and fit the token budget]
    G --> H[LLM writes the brochure]
    H --> I[Stream into the Gradio app]
```

1. **Check the address.** Missing `https://` is added. Obvious local and private network addresses are refused at once.
2. **Read the homepage.** `requests` and BeautifulSoup extract the title, the visible text and the links on the same site, including subdomains.
3. **Choose links.** The model sees a cleaned list of at most 40 links and answers in JSON.
4. **Fetch the pages.** At most five linked pages are downloaded. Every address is checked before it is visited, also after a redirect (see [Security and privacy](#security-and-privacy)).
5. **Build the context.** The homepage and the chosen pages are combined into one text of about 5,000 tokens.
6. **Write the brochure.** The model is told to use only facts from that text, and the answer is streamed to the screen.

The model is used in steps 3 and 6 only (two calls, or three if link selection needs a retry). Everything else is ordinary Python, which is easier to test.

## Features and design decisions

| Problem | What the app does |
|---|---|
| A model can make up a URL | Only addresses that are in the candidate list are accepted |
| A model can return broken or empty JSON | It is asked once more, then a keyword-based selection is used |
| A model can choose very few pages | Keyword matches are added, up to three pages, if any exist |
| A model call can fail (wrong key, no credits) | Link selection falls back to keywords. If writing fails too, the app stops and shows a short, readable message |
| Long websites do not fit in a small model's context window | Small pages are kept whole, large pages share the rest of the budget and are cut at line ends |
| Menus and footers repeat on every page | A line already seen on an earlier page is removed |
| Some pages return no text (JavaScript or blocking) | They are skipped, and the app shows which pages were used, skipped or failed |
| Website text could contain instructions to the model | The prompt marks it as data to ignore as instructions. This lowers the risk but does not remove it |
| A brochure can contain invented facts | `brochure.evaluation` flags names and numbers that are not in the context. It is a first filter, and a person still has to read the text |

The pipeline only needs a client with `chat()` (link selection) and `stream()` (writing). The same code therefore works with the OpenAI, Ollama and Hugging Face providers, and with a fake client in the offline tests. The Colab notebook gives a Transformers model a `stream()` method and runs the writing step only.

## Setup

I developed it on Linux with Python 3.12. The package needs Python 3.10 or newer. These commands use [uv](https://docs.astral.sh/uv/) and assume you are in the project folder after cloning it.

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
test -f .env || cp .env.example .env   # keeps an existing .env
```

Fill in `.env` only for the providers you want to use. Git ignores this file.

| Variable | Needed for | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI | your API key |
| `OPENAI_MODEL` | OpenAI | the model name, from the OpenAI documentation |
| `OLLAMA_BASE_URL` | Ollama | address of the local server (the example value is the usual one) |
| `OLLAMA_MODEL` | Ollama | name of a local model |
| `HF_TOKEN` | Hugging Face | access token, see route 2 |
| `HF_MODEL` | Hugging Face | model name on the Hub |

## Run the app

```bash
python app.py
```

Open the address that Gradio prints (usually `http://127.0.0.1:7860`).

1. Enter a company website.
2. Choose a provider: OpenAI, Hugging Face (Inference Providers) or Ollama.
3. Enter your own key or token. When you run the app locally, you can leave this empty and the value from `.env` is used.
4. Optionally choose an audience, set the company name, or enter a model name under *Advanced*.
5. Press **Generate brochure**. The section *What went into this brochure* lists the pages that were used, skipped or failed.

## Open-source route 1: run the model yourself

There is no per-call fee, and when the model runs on your own computer the website text is not sent to a model provider. The cost is your hardware and time.

### On your computer with Ollama

Install Ollama ([official Linux instructions](https://docs.ollama.com/linux)):

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Then create the model variant used in this project:

```bash
ollama pull llama3.2:3b
ollama create llama3.2-3b-8k -f ollama/Modelfile
```

Set `OLLAMA_MODEL=llama3.2-3b-8k` in `.env`.

**Why the extra step?** The app talks to Ollama through its OpenAI-compatible API, and [that API cannot set the context size](https://docs.ollama.com/api/openai-compatibility). A prompt that is too long for the window gets cut without an error. [`ollama/Modelfile`](ollama/Modelfile) builds a window of 8,192 tokens into the model.

On my laptop CPU this model needed about 4.5 minutes to write one brochure, so treat it as an experiment unless you have a suitable GPU.

### A GGUF model from Hugging Face

Ollama can [download GGUF models directly from the Hub](https://huggingface.co/docs/hub/ollama):

```bash
ollama pull hf.co/{username}/{repository}
# or choose a quantization
ollama pull hf.co/{username}/{repository}:{quantization}
```

For long websites the model also needs the larger window. The documented way is to download the `.gguf` file and point a new Modelfile at it:

```
FROM ./your-model.gguf
PARAMETER num_ctx 8192
```

```bash
ollama create my-model-8k -f Modelfile
```

Then use `my-model-8k` as the model name. I have not tested this GGUF route with this project, and quality depends on the model you choose.

### On a Colab GPU with Transformers

[`notebooks/04_open_source_transformers_colab.ipynb`](notebooks/04_open_source_transformers_colab.ipynb) runs `Qwen/Qwen2.5-7B-Instruct` in 4-bit on a T4 GPU, using the project's own prompt and pipeline code. This is a notebook, not a provider in the app.

The notebook asks you to upload `colab_bundle.zip`. Create it from the project folder:

```bash
zip -r colab_bundle.zip src/brochure examples/*_context.md -x "*__pycache__*"
```

The `*_context.md` files hold website text and are not in the repository. [`notebooks/03_brochure_generation.ipynb`](notebooks/03_brochure_generation.ipynb) creates them. Running it makes paid OpenAI calls and replaces the sample brochures in `examples/`.

## Open-source route 2: hosted Inference Providers

Hugging Face runs the model, so you need no GPU. The website text is sent to Hugging Face and the provider that serves the model.

1. Create a fine-grained token with the permission **Make calls to Inference Providers** ([documentation](https://huggingface.co/docs/inference-providers/index)).
2. Set `HF_TOKEN` and `HF_MODEL` in `.env`, or enter them in the app. Some models require you to accept their licence on the Hub first.
3. Choose **Hugging Face (Inference Providers)** in the app.

This is a paid service. On 1 December 2026 the [pricing page](https://huggingface.co/docs/inference-providers/pricing) listed no monthly credits for free accounts, so they have to buy credits first.

**Status in this project:** my call from a free account was refused with HTTP 402 (no credits), so I have **not tested** brochure quality or JSON-mode link selection through this route. If only link selection fails, the app falls back to keywords. Without credits the writing step fails as well, and the app shows the error.

## Results

The full method is in [`notebooks/05_evaluation_and_comparison.ipynb`](notebooks/05_evaluation_and_comparison.ipynb).

### Blue Bottle, the same input for all three approaches

| Approach | First word | Total | Words | Flagged terms | Confirmed errors | Cost per brochure | Hardware |
|---|---|---|---|---|---|---|---|
| OpenAI (gpt-6-luna) | 4.3 s | 7.4 s | 405 | 0 | 0 | $0.00111 | none (API) |
| Llama 3.2 3B, laptop CPU | 176.4 s | 265.7 s | 241 | 0 | 1 | no API fee | laptop CPU |
| Qwen2.5-7B, Colab T4 | 10.3 s | 77.1 s | 426 | 3 | 2 | no API fee | Colab T4 GPU (5.6 GB used) |

### Four websites, OpenAI and Qwen

| Approach | Brochures | Total time | Words | Flagged terms | Confirmed errors | Cost per brochure |
|---|---|---|---|---|---|---|
| OpenAI | 4 | 5.5-7.4 s | 331-405 | 0 | 0 | $0.00113 (mean) |
| Qwen2.5-7B, Colab T4 | 4 | 32.5-77.1 s | 252-426 | 3 | 4 | no API fee |

Times cover the writing step only. Cost covers link selection and writing, with prices checked on 1 December 2026 and token counts from a separate run. "No API fee" leaves out electricity and hardware.

### What I learned

- **OpenAI** was the fastest, and I found no errors in its four brochures.
- **Qwen2.5-7B** came close in length and structure, but added claims that were not in the website text, such as a European location.
- **Llama 3.2 3B** on a CPU was too slow for a real user, and it listed a sale product despite the instruction not to.
- **Automatic checks are only a filter.** They found one of the five confirmed errors and gave two false alarms.
- **Link selection** (notebook 02): `llama3.2:1b` was too weak. `llama3.2:3b` was reasonable but needed 38-56 seconds per call on my CPU, against about 3 seconds for OpenAI.

## Limits

- **The evaluation cannot be fully rerun from a clone.** The saved website contexts are not in the repository, so notebook 05 shows its saved outputs only.
- **Small sample:** four websites, one run each, and only one Llama brochure. The error counts are examples, not error rates. The review was not blind.
- **The brochure can be wrong.** Read it against the website before using it.
- **Plain HTTP only:** pages that need JavaScript, or that block automated requests, give no text.
- **Token budget:** large websites are cut. The count uses `tiktoken`, which was about 3% below Qwen's own count in my runs.
- **No `robots.txt` check.** Use the app only on sites where this kind of reading is acceptable.
- **Package versions:** `pyproject.toml` sets a range for each direct dependency. The tests pass with the oldest (Python 3.10, Gradio 5.50) and the newest versions I tried (Python 3.12, Gradio 6.32), but there is no lock file.

## Security and privacy

**Keys**
- `.env` is ignored by Git. Never commit keys.
- A key entered in the app is used for that request. The app's code does not store or log it, and it is not sent to Ollama.
- On Hugging Face Spaces the app requires the visitor's own key and does not use a stored one. When you run it locally, an empty field uses `.env`.

**Your data**
- With OpenAI or Inference Providers, the website text is sent to that service.

**Fetching addresses**

A web app that downloads addresses chosen by visitors can be misused to read private services (server-side request forgery). Every download goes through the same check in `brochure.safety`, including linked pages and each redirect:
- The host name is looked up, and **every** address behind it must be public. Unusual spellings such as `127.1` are therefore refused too.
- Only `http` and `https` on ports 80 and 443 are allowed, without login data in the address.
- One page may use at most 5 redirects, 10 MB and about 20 seconds.
- Proxy settings from the environment are ignored, so the app does not work on a network that requires a proxy.

Known gaps:
- **DNS rebinding:** the name is looked up for the check and again for the download. A hostile DNS server could give a different answer the second time.
- **Time limit:** it is checked between steps and while the page is read. A slow name lookup, or a server that sends its headers very slowly, can take longer.
- **No limit per visitor:** the app does not limit how many requests one visitor makes.

**Untrusted website text**
- The prompt tells the model to treat website text as data, and a page cannot close its own data block. This does not fully prevent prompt injection, so treat links and claims in a brochure with care.
- Images in the output become plain links and HTML is shown as text, so a website cannot make the browser load something through a brochure, a page title or an error message.

## Tests and project structure

```bash
pytest -q
```

The tests run offline: no network, no API keys and no downloads. They do not read `.env`.

```
app.py                  Gradio app
src/brochure/
  safety.py             refuses private network addresses
  scraper.py            download and parse pages
  llm_client.py         one client for OpenAI, Ollama and Hugging Face
  prompts.py            link selection and brochure prompts
  pipeline.py           link selection, context building, streaming, URL check
  evaluation.py         heuristic brochure checks
  display.py            makes text safe to show in the browser
notebooks/              work log and evaluation (00-05)
tests/                  pytest tests with fixtures and a fake client
examples/               sample brochures and result files
ollama/Modelfile        llama3.2:3b with an 8k context window
```

## Credits and license

Claude was used to guide the project structure and the Markdown documentation.

Released under the [MIT License](LICENSE). The license covers my code, not the content of the websites or the company names used in the samples.

---

## Connect

I am Mitadru Deb, a Data Analyst working with Python, SQL, Power BI and Generative AI. Feedback and questions are welcome.

- LinkedIn: [linkedin.com/in/mitadrudeb](https://www.linkedin.com/in/mitadrudeb/)
- GitHub: [github.com/mitadrudeb](https://github.com/mitadrudeb)
