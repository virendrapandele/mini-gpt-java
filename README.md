# mini-gpt-java

A small GPT written from scratch in Java 21, with an HTTP API that streams text as it is generated.

There is no machine-learning library, web framework or JSON library behind it. The automatic differentiation, transformer, optimiser and server are all in this repository, and JUnit is the only dependency.

![The web page generating text](docs/screenshot.png)

## Run it

You need JDK 21. A trained model is included, so there is nothing to download or train first.

```bash
./gradlew build
java -jar build/libs/mini-gpt-java-1.0.0.jar serve
```

Then open http://localhost:8080.

To generate text in the terminal instead:

```bash
java -jar build/libs/mini-gpt-java-1.0.0.jar generate --prompt "ROMEO:" --tokens 300
```

## What to expect

The included model has 619,969 parameters and learned from about 1 MB of Shakespeare, one character at a time. It picks up spelling, speaker names and the layout of a play. It does not answer questions or follow instructions, and its sentences often make no sense. Models that can do those things are thousands of times larger.

Sample output for the prompt `ROMEO:` with temperature 0.8 and seed 7:

```text
ROMEO:
Thou body the him the corning.

DUKE VINCENTIO:
Good shall in his prince o' the dishurth,
Where the verume to me hour lord.

LUCIO:
O my not that if alreets, you and from them
Here with my childen sile starm it. Thout my beseech sin too
Cousin the gracious of make conjuctive queen,
My sain with of
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/generate` | Returns the finished text as JSON |
| POST | `/api/v1/generate/stream` | Streams each character as a server-sent event |
| GET | `/api/v1/model` | Model size and shape |
| GET | `/metrics` | Request and token counts |
| GET | `/health` | Health check |

```bash
curl -X POST localhost:8080/api/v1/generate \
  -d '{"prompt": "JULIET:", "maxTokens": 100, "temperature": 0.8, "topK": 40, "seed": 7}'
```

Only `prompt` is required. Errors come back as JSON with a `status` and an `error` message. The model only knows the 65 characters in its training text, so other characters return a 400.

## How it works

```text
text -> CharTokenizer -> token + position embeddings
     -> 3 x [ layer norm -> self-attention -> layer norm -> feed-forward ]
     -> layer norm -> linear -> a score for each possible next character
```

| Package | Contents |
|---|---|
| `tensor` | Matrices that record their history, plus each operation's backward pass |
| `model` | The transformer, checkpoint format and text generation |
| `train` | AdamW, learning-rate schedule and training loop |
| `server` | HTTP API, request validation and JSON |

Some design choices:

- **Gradients are checked numerically.** Tests compare every hand-derived backward pass with a finite-difference estimate, because a wrong gradient often still trains, only worse.
- **Generation is limited, not queued.** It is CPU-bound, so extra threads would only slow every request. When all slots are busy the API returns 429 immediately.
- **Disconnecting stops the work.** If a streaming client goes away, generation ends and its slot is freed.
- **Results are repeatable.** The same prompt, options and seed always give the same text.

## Train your own

Any UTF-8 text file works:

```bash
java -jar build/libs/mini-gpt-java-1.0.0.jar train --data my-text.txt --out models/mine.bin
java -jar build/libs/mini-gpt-java-1.0.0.jar serve --model models/mine.bin
```

The included model was trained with `--steps 2500`, which took 28 minutes on two CPU cores and reached a validation loss of 1.72.

## Limitations

- It runs on the CPU only.
- It sees at most the last 64 characters when choosing the next one.
- It recomputes attention for every new character. A key-value cache would make generation faster.

## Credits

The training text is Shakespeare's work, in the public domain, using the [Tiny Shakespeare](https://github.com/karpathy/char-rnn) file prepared by Andrej Karpathy. The architecture follows GPT-2.

Released under the [MIT License](LICENSE).
