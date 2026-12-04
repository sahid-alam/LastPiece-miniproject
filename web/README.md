# LastPiece shop (web)

The demo shop's front end. All data comes from the Python API in `../api/`,
proxied through Next.js at `/api` (see `next.config.ts`). Why it exists, and
what is demo-only rather than evaluated, is recorded in `docs/DECISIONS.md` (D19).

## Run it

From the repo root:

```bash
./run_demo.sh            # API on :8410 + site on :3000, real catalogue if present
./run_demo.sh synthetic  # no dataset or model needed
./run_demo.sh --prod     # production build: use this for the presentation
```

First time: `cd web && npm install` (Node 20+).

## Pages

| Route | What it shows |
|---|---|
| `/` | Search, categories, and pieces nobody has seen yet |
| `/search?q=` | Text or photo search, with typo fixes and removable filters |
| `/item/[id]` | One piece, Buy, similar pieces still for sale, how they were picked, comparison with plain similarity |
| `/sell` | List a new piece; it is searchable at once |
| `/insights` | Coverage and stock for this session |

Every screen polls `/api/stats` and refetches when stock changes, so a piece
bought on one device disappears from the others within about 3 seconds.
