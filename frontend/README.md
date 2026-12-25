# News Sentiment Analyzer: the static site

React 19 + TypeScript + Vite. The site is static: it reads only its own data file,
`public/data/site-data.json`, and needs no API (ADR-068, ADR-074). It is published to GitHub Pages
at https://dhrupal-01.github.io/Sentiment-Analyzer/; [docs/DEPLOYMENT.md](../docs/DEPLOYMENT.md)
explains how.

## Pages

Routes use the URL hash, so the site works on GitHub Pages without rewrite rules.

| Route       | What it shows                                                                                                                                                                                                                        |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `#/`        | Results: result tables 1, 2 and 3 with their intervals, main and exploratory results apart, and the study's limits.                                                                                                                  |
| `#/explore` | Every SEntFiN single test headline and Financial PhraseBank test sentence, with its label and each model's label. For the faithfulness sample, the three explanations as highlighted words, with their normalized comprehensiveness. |
| `#/try`     | Try a headline: the SEntFiN model, as int8 ONNX, runs in the visitor's browser from Hugging Face, with a live occlusion explanation. Nothing is downloaded until the visitor asks.                                                   |

## Where the numbers come from

- **The data file**: `scripts/build_site_data.py` writes `public/data/site-data.json` from
  `reports/` and `data/`. The zod schema in `src/data/siteData.ts` defines it. The site parses the
  file with that schema, and the script validates against its JSON Schema export,
  `src/data/site-data.schema.json` (ADR-072).
- **One path for numbers**: Every number a page shows goes through `<Num>` (`src/components/Num.tsx`),
  and every string from the data through `<DataText>`. The site rounds a value only to display it,
  with the formats in `src/lib/format.ts`.
- **The tests**: The page tests (`src/test/*Page.test.tsx`) check each shown value against the data
  with `tracePage` (`src/test/numbers.ts`). They fail if any other number appears in the page's
  text. They also render each page from a copy of the data in which every number is moved by a
  tiny amount of its own, and keep the field of each number shown as a snapshot in
  `src/test/fields/`. A number from the wrong field, or typed by hand, changes that list and fails
  (ADR-073).

## Design

- **Cold to warm, never red to green.** Negative is indigo, neutral is slate, positive is amber,
  readable for colour-blind viewers. Every coloured mark also has a text label.
- **Explanations on the words themselves.** Word weights are drawn as highlights on the
  headline, with the strongest words listed underneath.
- **Missing data is stated, never filled.** A model that was not run is shown as "not run", and a
  drop that is not reported says why.

Typeface: Schibsted Grotesk, self-hosted through `@fontsource-variable/schibsted-grotesk`. Light
and dark themes follow the system setting and can be switched from the top bar.

## Scripts

```bash
npm install
npm run dev         # http://localhost:5173/Sentiment-Analyzer/
npm test            # Vitest + Testing Library
npm run lint        # ESLint
npm run format      # Prettier check
npm run build       # Type-check (strict) and build to dist/
npm run check:site  # Check dist/ in headless Chrome at 380 and 1280 px, with no API
```

`scripts/browser-check.mjs` runs the live model in headless Chrome through the site's own code. It
is called by `python scripts/demo_model.py browser-check` (ADR-071), not on its own.

## Layout

```
src/
  data/         the site data's schema, its JSON Schema export, and the hook that loads it
  lib/          formatting, the hash router, the live model, text spans
  components/   numbers and data text, result table cells, word weights, shared primitives
  pages/        Results, Explore and Try a headline, each loaded lazily
  checks/       the code that checks/browser-check.html runs for the browser check
  test/         unit, component and page tests
```
