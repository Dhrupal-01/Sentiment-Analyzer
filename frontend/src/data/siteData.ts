/**
 * The site's data (ADR-072): one file, public/data/site-data.json, that
 * scripts/build_site_data.py writes from reports/ and data/. Every number the site shows
 * comes from it; none is typed into a page.
 *
 * This schema is the only definition of the file. A test exports it to
 * site-data.schema.json, which Python validates the file against before writing it, and the
 * site checks the file with it again when it reads it. A change to the file's shape bumps
 * SITE_DATA_VERSION.
 */
import { z } from 'zod';

export const SITE_DATA_VERSION = 1;

const Label = z.enum(['negative', 'neutral', 'positive']);
const Kind = z.enum(['main', 'exploratory']);
const Count = z.number().int().nonnegative();

/** A percentile bootstrap interval; its level is given next to it where a report records it. */
const interval = { ci_low: z.number(), ci_high: z.number() };

const Model = z.strictObject({
  id: z.string(),
  name: z.string(),
  training: z.string(),
  trained_on_sentfin: z.boolean(),
});

const Dataset = z.strictObject({
  key: z.string(),
  title: z.string(),
  name: z.string(),
  subset: z.string().nullable(),
  citation: z.string(),
  source_url: z.string(),
  licence: z.string(),
  licence_url: z.string().nullable(),
  /** The licence's notice, where the licence asks for it to be shown with the data. */
  licence_notice: z.string().nullable(),
  /** Whose text the items are, when the dataset's authors did not write it. */
  text_owner: z.string().nullable(),
  items: Count,
});

const MacroF1 = z.strictObject({ macro_f1: z.number(), ...interval });

const DomainGapRow = z.strictObject({
  model: z.string(),
  phrasebank: MacroF1.nullable(),
  phrasebank_status: z.enum(['scored', 'contaminated', 'not_scored', 'not_run']),
  sentfin: MacroF1.nullable(),
  seeds: z
    .strictObject({
      mean: z.number(),
      std: z.number(),
      seeds: z.array(z.number().int()),
      best_seed: z.number().int(),
    })
    .nullable(),
  drop: z.strictObject({ difference: z.number(), ...interval, kind: Kind }).nullable(),
  drop_status: z.enum(['reported', 'not_reported', 'not_scored', 'not_run']),
  drop_reason: z.string().nullable(),
});

const Comparison = z.strictObject({
  a: z.string(),
  b: z.string(),
  kind: Kind,
  macro_f1_a: z.number(),
  macro_f1_b: z.number(),
  difference: z.number(),
  ...interval,
});

const DecisionSet = z.strictObject({
  key: z.string(),
  title: z.string(),
  headlines: Count,
  decisions: Count,
  ceiling: z.number(),
  models: z.record(z.string(), z.strictObject({ accuracy: z.number(), ...interval })),
});

const FaithfulnessScore = z.strictObject({
  model: z.string(),
  method: z.string(),
  set: z.string(),
  mean: z.number(),
  ...interval,
});

const FaithfulnessComparison = z.strictObject({
  /** 1 to 6 for the main comparisons of ADR-052, in their order; null otherwise. */
  id: z.number().int().nullable(),
  kind: Kind,
  /** methods: a − b on one set; sets: set a − set b for one method. */
  type: z.enum(['methods', 'sets', 'sets_exact_bounds']),
  model: z.string(),
  set: z.string().nullable(),
  method: z.string().nullable(),
  a: z.string(),
  b: z.string(),
  mean: z.number(),
  ...interval,
  ci_excludes_zero: z.boolean(),
});

const Faithfulness = z.strictObject({
  metric: z.literal('comprehensiveness'),
  sets: z.array(z.strictObject({ key: z.string(), title: z.string(), headlines: Count })),
  methods: z.array(
    z.strictObject({ key: z.string(), title: z.string(), approximation: z.string().nullable() })
  ),
  /** Model keys in the site's order, then "pooled", the average over the models. */
  models: z.array(z.string()),
  pooled_title: z.string(),
  scores: z.array(FaithfulnessScore),
  comparisons: z.array(FaithfulnessComparison),
  /** How many headlines of each set have exact bounds; the share weights strata as Table 3. */
  exact_bounds: z.array(
    z.strictObject({ set: z.string(), headlines: Count, exact: Count, share: z.number() })
  ),
  sample_size: Count,
  sample_seed: z.number().int(),
  resamples: Count,
  confidence: z.number(),
  comparison_resamples: Count,
  comparison_confidence: z.number(),
  exact_bounds_words: Count,
  beam_size: Count,
});

const ExploreSet = z.strictObject({
  key: z.string(),
  /** The models with a label for every item, in the site's order. */
  models: z.array(z.string()),
  items: z.array(
    z.strictObject({
      id: z.number().int(),
      text: z.string(),
      label: Label,
      /** Each model's label, in the order of models. */
      predictions: z.array(Label),
    })
  ),
});

const Explanation = z.strictObject({
  id: z.number().int(),
  model: z.string(),
  /** The label predicted for the whole headline, whose probability the weights explain. */
  label: Label,
  words: z.array(z.string()),
  /** Null when the recomputed weights failed their check (ADR-069): scores, no highlights. */
  weights: z.record(z.string(), z.array(z.number())).nullable(),
  comprehensiveness: z.record(z.string(), z.number()),
  bounds: z.enum(['exact', 'beam']),
});

const Explanations = z.strictObject({
  set: z.string(),
  models: z.array(z.string()),
  methods: z.array(z.string()),
  recomputed: z.strictObject({
    check_headlines: Count,
    tolerance: z.number(),
    largest_check_gap: z.number(),
    largest_replay_gap: z.number(),
  }),
  items: z.array(Explanation),
});

const LiveModel = z.strictObject({
  repo: z.string(),
  /** The commit of the repository the site loads, from reports/demo/hub_check.json. */
  revision: z.string().regex(/^[0-9a-f]{40}$/),
  file: z.string(),
  bytes: Count,
  sha256: z.string(),
  headlines: Count,
  macro_f1_pytorch: z.number(),
  macro_f1_int8: z.number(),
  macro_f1_drop: z.number(),
  drop_limit: z.number(),
  labels_as_pytorch: Count,
  browser_check: z.strictObject({
    headlines: Count,
    labels_equal: Count,
    largest_probability_gap: z.number(),
    largest_weight_gap: z.number(),
    tolerance: z.number(),
  }),
  examples: z.array(z.strictObject({ id: z.number().int(), text: z.string() })),
});

export const SiteData = z.strictObject({
  schema_version: z.literal(SITE_DATA_VERSION),
  generated_by: z.literal('scripts/build_site_data.py'),
  /** Every file the data was built from, with its SHA-256. */
  sources: z.array(z.strictObject({ path: z.string(), sha256: z.string() })),
  default_model: z.string(),
  /** Every model, ordered by macro-F1 on SEntFiN single test, highest first. */
  models: z.array(Model),
  datasets: z.array(Dataset),
  results: z.strictObject({
    domain_gap: z.strictObject({
      phrasebank_items: Count,
      sentfin_items: Count,
      drop_resamples: Count,
      drop_seed: z.number().int(),
      drop_confidence: z.number(),
      rows: z.array(DomainGapRow),
    }),
    sentfin_comparisons: z.strictObject({
      resamples: Count,
      seed: z.number().int(),
      confidence: z.number(),
      items: z.array(Comparison),
    }),
    decisions: z.strictObject({
      resamples: Count,
      seed: z.number().int(),
      confidence: z.number(),
      sets: z.array(DecisionSet),
    }),
    faithfulness: Faithfulness,
  }),
  explore: z.strictObject({ sets: z.array(ExploreSet), explanations: Explanations }),
  live_model: LiveModel,
});

export type SiteData = z.infer<typeof SiteData>;
export type SiteModel = z.infer<typeof Model>;
export type SiteDataset = z.infer<typeof Dataset>;
export type DomainGapRow = z.infer<typeof DomainGapRow>;
export type FaithfulnessComparison = z.infer<typeof FaithfulnessComparison>;
export type ExplanationItem = z.infer<typeof Explanation>;
export type ExploreSet = z.infer<typeof ExploreSet>;
export type SentimentLabel = z.infer<typeof Label>;

/** The schema as JSON Schema, for scripts/build_site_data.py to validate against. */
export function siteDataJsonSchema(): string {
  return JSON.stringify(z.toJSONSchema(SiteData), null, 2) + '\n';
}

/** Check data read from the network against the schema; say where it does not match. */
export function parseSiteData(raw: unknown): SiteData {
  const parsed = SiteData.safeParse(raw);
  if (!parsed.success) {
    throw new Error(`The site's data does not match its schema:\n${z.prettifyError(parsed.error)}`);
  }
  return parsed.data;
}
