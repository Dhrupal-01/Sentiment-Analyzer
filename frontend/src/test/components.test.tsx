import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, apiClient } from '../api/client';
import type { ModelMetadataItem } from '../api/types';
import { ValenceMarker } from '../components/primitives';
import { TokenMarkup } from '../components/TokenMarkup';
import HeadlinesPage from '../pages/HeadlinesPage';
import ResultsPage from '../pages/ResultsPage';
import TryPage from '../pages/TryPage';

afterEach(() => {
  vi.restoreAllMocks();
});

describe('TokenMarkup', () => {
  it('marks words by the direction they moved the score', () => {
    const { container } = render(
      <TokenMarkup
        text="Not a bad quarter"
        attributions={[
          { token: 'Not', weight: 0.9 },
          { token: 'a', weight: 0 },
          { token: 'bad', weight: -0.3 },
          { token: 'quarter', weight: 0 },
        ]}
      />
    );
    const marked = container.querySelectorAll('.markup__token');
    expect(marked).toHaveLength(2);
    expect(marked[0]).toHaveAttribute('data-sign', 'positive');
    expect(marked[1]).toHaveAttribute('data-sign', 'negative');
    expect(container.textContent).toContain('quarter');
  });
});

describe('ValenceMarker', () => {
  it('describes the score for screen readers', () => {
    render(<ValenceMarker score={-0.45} label="negative" />);
    expect(screen.getByRole('img')).toHaveAttribute(
      'aria-label',
      'Score −0.45 on a scale from −1 to +1'
    );
  });
});

describe('TryPage', () => {
  it('shows working models and lists the ones the server cannot run', async () => {
    vi.spyOn(apiClient, 'analyze').mockImplementation(async ({ models }) => {
      const model = models?.[0] ?? 'vader';
      if (model !== 'vader') {
        throw new ApiError('INTERNAL_SERVER_ERROR', 'An unexpected server error occurred.', 500);
      }
      return {
        texts_count: 1,
        models: ['vader'],
        results: [
          {
            text: 'Stocks rally',
            predictions: {
              vader: {
                label: 'positive',
                score: 0.4,
                probabilities: { positive: 0.6, neutral: 0.4, negative: 0 },
                model_version: '3.3.2',
              },
            },
          },
        ],
      };
    });
    vi.spyOn(apiClient, 'explain').mockResolvedValue({
      text: 'Stocks rally',
      model_name: 'vader',
      model_version: '3.3.2',
      method: 'occlusion',
      prediction_label: 'positive',
      prediction_score: 0.4,
      attributions: [
        { token: 'Stocks', weight: 0 },
        { token: 'rally', weight: 0.4 },
      ],
      is_approximation: false,
    });

    render(<TryPage registeredModels={['roberta', 'vader']} />);
    await userEvent.type(screen.getByLabelText('Headline'), 'Stocks rally');
    await userEvent.click(screen.getByRole('button', { name: 'Score headline' }));

    expect(await screen.findByText('RoBERTa is not available on this server')).toBeInTheDocument();
    await waitFor(() => expect(screen.getByText('+0.40')).toBeInTheDocument());
    expect(apiClient.analyze).toHaveBeenCalledWith({ texts: ['Stocks rally'], models: ['vader'] });
    expect(apiClient.analyze).toHaveBeenCalledWith({
      texts: ['Stocks rally'],
      models: ['roberta'],
    });
  });
});

describe('HeadlinesPage', () => {
  it('shows stored labels for list-shaped predictions instead of "unscored"', async () => {
    vi.spyOn(apiClient, 'listTopics').mockResolvedValue({
      total: 1,
      topics: [
        {
          id: 7,
          name: 'markets',
          query: 'stocks',
          is_active: true,
          created_at: '2026-10-01T00:00:00Z',
          article_count: 1,
        },
      ],
    });
    vi.spyOn(apiClient, 'getTopicSummary').mockResolvedValue({
      topic_id: 7,
      topic_name: 'markets',
      model_name: 'vader',
      total_headlines: 1,
      sentiment_distribution: { positive: 0, neutral: 0, negative: 1 },
      sentiment_percentages: { positive: 0, neutral: 0, negative: 100 },
      average_score: -0.6,
      date_range: { start: null, end: null },
    });
    vi.spyOn(apiClient, 'getTopicTrend').mockResolvedValue({
      topic_id: 7,
      topic_name: 'markets',
      model_name: 'vader',
      time_series: [],
    });
    vi.spyOn(apiClient, 'getTopicHeadlines').mockResolvedValue({
      total: 1,
      page: 1,
      page_size: 100,
      total_pages: 1,
      items: [
        {
          id: 1,
          title: 'Bank collapses amid fraud probe',
          url: 'https://example.com/1',
          outlet: 'Reuters',
          published_at: '2026-10-02T09:00:00Z',
          topic: 'markets',
          provider: 'gdelt',
          predictions: [
            {
              model_name: 'vader',
              model_version: '3.3.2',
              label: 'negative',
              score: -0.6,
              probabilities: {},
              created_at: '2026-10-02T09:00:00Z',
            },
          ],
        },
      ],
    });

    render(
      <HeadlinesPage
        params={new URLSearchParams()}
        replaceParams={() => undefined}
        registeredModels={['vader']}
      />
    );

    expect(await screen.findByText('Bank collapses amid fraud probe')).toBeInTheDocument();
    const list = within(screen.getByRole('list'));
    expect(list.getByText('\u22120.60')).toBeInTheDocument();
    expect(list.getByText('Negative')).toBeInTheDocument();
  });
});

describe('HeadlinesPage admin flag', () => {
  const renderEmpty = async () => {
    vi.spyOn(apiClient, 'listTopics').mockResolvedValue({ total: 0, topics: [] });
    render(
      <HeadlinesPage
        params={new URLSearchParams()}
        replaceParams={() => undefined}
        registeredModels={['vader']}
      />
    );
    expect(await screen.findByText('No topics yet')).toBeInTheDocument();
  };

  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it('hides "Add topic" unless VITE_ENABLE_ADMIN is set', async () => {
    vi.stubEnv('VITE_ENABLE_ADMIN', '');
    await renderEmpty();
    expect(screen.queryByRole('button', { name: /add topic/i })).not.toBeInTheDocument();
  });

  it('shows "Add topic" and asks for the API key when VITE_ENABLE_ADMIN=true', async () => {
    vi.stubEnv('VITE_ENABLE_ADMIN', 'true');
    await renderEmpty();
    await userEvent.click(screen.getByRole('button', { name: /add topic/i }));
    expect(screen.getByLabelText(/api key/i)).toHaveAttribute('type', 'password');
  });
});

describe('ResultsPage', () => {
  const scores = {
    accuracy: 0.5906,
    macro_f1: 0.5068,
    bootstrap_ci_macro_f1: [0.4463, 0.5685],
    sample_size: 342,
    provenance: null,
  };
  const vader: ModelMetadataItem = {
    name: 'vader',
    version: '3.3.2',
    domain: 'VADER lexicon',
    is_contaminated: false,
    contamination_reason: null,
    evaluation_metrics: { financial_phrasebank: scores },
    explainability_metrics: {
      deletion_aopc_gain: 0.2615,
      plausibility_top3_f1: null,
    },
  };

  it('labels datasets readably instead of showing the raw key', () => {
    render(<ResultsPage models={[vader]} loading={false} error={null} />);
    expect(screen.getAllByText('Financial PhraseBank (test)').length).toBeGreaterThan(0);
    expect(screen.queryByText('financial_phrasebank')).toBeNull();
  });

  it('labels the SEntFiN sets readably', () => {
    const model: ModelMetadataItem = {
      ...vader,
      evaluation_metrics: { sentfin_single_test: scores, sentfin_agree: scores },
    };
    render(<ResultsPage models={[model]} loading={false} error={null} />);
    expect(screen.getAllByText('SEntFiN single (test)').length).toBeGreaterThan(0);
    expect(screen.getAllByText('SEntFiN agree').length).toBeGreaterThan(0);
    expect(screen.queryByText('sentfin_single_test')).toBeNull();
    expect(screen.queryByText('sentfin_agree')).toBeNull();
  });

  it('names the benchmark FinBERT was trained on, as it is also scored on SEntFiN', () => {
    const finbert: ModelMetadataItem = {
      ...vader,
      name: 'finbert',
      is_contaminated: true,
      contamination_reason: 'Fine-tuned on the Financial PhraseBank.',
      evaluation_metrics: { financial_phrasebank: scores, sentfin_single_test: scores },
    };
    render(<ResultsPage models={[finbert]} loading={false} error={null} />);
    expect(
      screen.getByText('Trained on the Financial PhraseBank, which it is scored on'),
    ).toBeInTheDocument();
  });

  it('does not claim that no explanation evaluation exists when none is shown', () => {
    // The faithfulness run explains the predicted label; the website explains the score
    // (ADR-053), so its explanations stay unevaluated even once that run is stored.
    const model: ModelMetadataItem = { ...vader, name: 'roberta', explainability_metrics: null };
    render(<ResultsPage models={[model]} loading={false} error={null} />);
    expect(
      screen.getByText('The score explanations shown on this site have not been evaluated.'),
    ).toBeInTheDocument();
    expect(screen.queryByText('No explanation evaluation stored.')).toBeNull();
  });

  it('shows faithfulness when plausibility has not been run', () => {
    render(<ResultsPage models={[vader]} loading={false} error={null} />);
    expect(screen.getByText('Faithfulness gain')).toBeInTheDocument();
    expect(screen.getByText('0.262')).toBeInTheDocument();
    expect(screen.getByText('Top-3 word match')).toBeInTheDocument();
    expect(screen.getByText('Not run')).toBeInTheDocument();
  });

  it('does not show the percentage of faithful samples', () => {
    render(<ResultsPage models={[vader]} loading={false} error={null} />);
    expect(screen.queryByText('Faithful samples')).toBeNull();
    expect(screen.queryByText('70.0%')).toBeNull();
  });
});
