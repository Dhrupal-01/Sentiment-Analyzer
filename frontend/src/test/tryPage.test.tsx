import { act, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { count, megabytes, plain } from '../lib/format';
import {
  LIVE_MODEL_FILE,
  type LiveExplanation,
  type LiveModel,
  type LiveSource,
  type LoadProgress,
} from '../lib/liveModel';
import TryPage from '../pages/TryPage';
import { committedSiteData, fieldsShown, markFields, tracePage } from './numbers';

const data = committedSiteData();
const live = data.live_model;

const explanation: LiveExplanation = {
  text: 'Shares rise',
  words: ['Shares', 'rise'],
  weights: [0.02, 0.61],
  label: 'positive',
  probabilities: { positive: 0.9, neutral: 0.07, negative: 0.03 },
};

function fakeModel(explain = vi.fn(async () => explanation)): LiveModel {
  return {
    predict: vi.fn(async () => ({
      label: 'positive' as const,
      probabilities: explanation.probabilities,
    })),
    explain,
    versions: { transformers: 'x', onnxruntime: 'y' },
  };
}

/** A loader the test finishes by hand, so it can see the page while the model loads. */
function controlledLoader() {
  let resolve: (m: LiveModel) => void = () => {};
  let reject: (e: Error) => void = () => {};
  let report: (p: LoadProgress) => void = () => {};
  const load = vi.fn(
    (_source: LiveSource, onProgress?: (p: LoadProgress) => void) =>
      new Promise<LiveModel>((res, rej) => {
        resolve = res;
        reject = rej;
        report = onProgress ?? (() => {});
      })
  );
  return {
    load,
    progress: (p: LoadProgress) => act(() => report(p)),
    finish: async (m: LiveModel) => act(async () => resolve(m)),
    fail: async (e: Error) => act(async () => reject(e)),
  };
}

describe('the Try page', () => {
  it('downloads nothing before the visitor asks, and says first how large the model is', async () => {
    const loader = controlledLoader();
    const { container } = render(<TryPage data={data} load={loader.load} />);
    // Let effects and timers run: still nothing may load.
    await act(() => new Promise((resolve) => setTimeout(resolve, 50)));
    expect(loader.load).not.toHaveBeenCalled();
    const button = screen.getByRole('button', {
      name: `Download the model (${megabytes(live.bytes)})`,
    });
    expect(button).toBeTruthy();
    expect(container).toHaveTextContent(`${megabytes(live.bytes)} (${count(live.bytes)} bytes)`);
    expect(screen.queryByRole('textbox')).toBeNull();
    expect(tracePage(container, data)).toEqual([]);
  });

  it('says it runs on the device and sends nothing, and how the live model differs', () => {
    const { container } = render(<TryPage data={data} load={controlledLoader().load} />);
    expect(container).toHaveTextContent('It runs on your device');
    expect(container).toHaveTextContent('sends nothing anywhere');
    expect(container).toHaveTextContent(
      `its macro-F1 is ${plain(live.macro_f1_int8, 4)}, against ${plain(live.macro_f1_pytorch, 4)} for the evaluated model: a drop of ${plain(live.macro_f1_drop, 4)}`
    );
    expect(live.macro_f1_drop).toBeLessThanOrEqual(live.drop_limit);
  });

  it('says what else downloads with the model, and from where', () => {
    const { container } = render(<TryPage data={data} load={controlledLoader().load} />);
    const panel = screen
      .getByRole('heading', { name: 'Download the model first' })
      .closest('section');
    expect(panel).toHaveTextContent(
      'Its tokenizer files, and the code that runs the model, which comes from this site, add several megabytes more.'
    );
    expect(container).toHaveTextContent(
      'When you ask for the model, your browser downloads it from Hugging Face, and the code that runs it from this site.'
    );
    expect(container).not.toHaveTextContent('The only requests are');
  });

  it('loads the public repository’s int8 model, the file reports/demo/ measured', async () => {
    const loader = controlledLoader();
    render(<TryPage data={data} load={loader.load} />);
    await userEvent.click(screen.getByRole('button', { name: /Download the model/ }));
    expect(loader.load).toHaveBeenCalledTimes(1);
    expect(loader.load.mock.calls[0]?.[0]).toEqual(
      live.revision ? { modelId: live.repo, revision: live.revision } : { modelId: live.repo }
    );
    expect(LIVE_MODEL_FILE).toBe(live.file);
  });

  it('shows the progress of the download', async () => {
    const loader = controlledLoader();
    render(<TryPage data={data} load={loader.load} />);
    await userEvent.click(screen.getByRole('button', { name: /Download the model/ }));
    expect(screen.getByText('Starting the download')).toBeTruthy();
    loader.progress({ loaded: 21_000_000, total: 86_000_000 });
    const bar = screen.getByRole('progressbar', { name: 'Download progress' });
    expect(bar).toHaveAttribute('value', '21000000');
    expect(bar).toHaveAttribute('max', '86000000');
    expect(screen.getByText('21.0 MB of 86.0 MB downloaded')).toBeTruthy();
  });

  it('analyzes a headline with the live model and explains it word by word', async () => {
    const loader = controlledLoader();
    const explain = vi.fn(async () => explanation);
    const { container } = render(<TryPage data={data} load={loader.load} />);
    await userEvent.click(screen.getByRole('button', { name: /Download the model/ }));
    await loader.finish(fakeModel(explain));
    await userEvent.type(screen.getByRole('textbox', { name: 'Headline' }), 'Shares rise');
    await userEvent.click(screen.getByRole('button', { name: 'Analyze' }));
    expect(explain).toHaveBeenCalledWith('Shares rise');
    const result = container.querySelector('.try-result') as HTMLElement;
    expect(within(result).getByText('0.900')).toBeTruthy();
    expect([...result.querySelectorAll('.ww__word')].map((w) => w.firstChild?.textContent)).toEqual(
      ['Shares', 'rise']
    );
    expect(result).toHaveTextContent('rise +0.610');
    // The live numbers are marked as computed in the browser; the rest of the page traces.
    expect(tracePage(container, data)).toEqual([]);
  });

  it('offers SEntFiN test headlines from the data as examples', async () => {
    const loader = controlledLoader();
    const explain = vi.fn(async () => explanation);
    render(<TryPage data={data} load={loader.load} />);
    await userEvent.click(screen.getByRole('button', { name: /Download the model/ }));
    await loader.finish(fakeModel(explain));
    const example = live.examples[0];
    if (!example) throw new Error('no example');
    await userEvent.click(screen.getByRole('button', { name: example.text }));
    expect(explain).toHaveBeenCalledWith(example.text);
    expect(screen.getByRole('textbox', { name: 'Headline' })).toHaveValue(example.text);
  });

  it('takes no other headline while one is being analyzed', async () => {
    const loader = controlledLoader();
    let finish: (value: LiveExplanation) => void = () => {};
    const explain = vi.fn(
      () =>
        new Promise<LiveExplanation>((resolve) => {
          finish = resolve;
        })
    );
    render(<TryPage data={data} load={loader.load} />);
    await userEvent.click(screen.getByRole('button', { name: /Download the model/ }));
    await loader.finish(fakeModel(explain));
    const [first, second] = live.examples;
    if (!first || !second) throw new Error('fewer than two examples');
    await userEvent.click(screen.getByRole('button', { name: first.text }));
    const other = screen.getByRole('button', { name: second.text });
    expect(other).toBeDisabled();
    expect(screen.getByRole('textbox', { name: 'Headline' })).toHaveAttribute('readonly');
    await userEvent.click(other);
    expect(explain).toHaveBeenCalledTimes(1);
    await act(async () => finish(explanation));
    expect(screen.getByRole('button', { name: second.text })).toBeEnabled();
  });

  it('shows why the model could not load, and lets the visitor try again', async () => {
    const loader = controlledLoader();
    render(<TryPage data={data} load={loader.load} />);
    await userEvent.click(screen.getByRole('button', { name: /Download the model/ }));
    await loader.fail(new Error('fetch failed: 404'));
    expect(screen.getByRole('alert')).toHaveTextContent('fetch failed: 404');
    await userEvent.click(screen.getByRole('button', { name: 'Try again' }));
    expect(loader.load).toHaveBeenCalledTimes(2);
  });

  it('shows why a headline could not be analyzed', async () => {
    const loader = controlledLoader();
    render(<TryPage data={data} load={loader.load} />);
    await userEvent.click(screen.getByRole('button', { name: /Download the model/ }));
    await loader.finish(fakeModel(vi.fn(async () => Promise.reject(new Error('out of memory')))));
    await userEvent.type(screen.getByRole('textbox', { name: 'Headline' }), 'Shares rise');
    await userEvent.click(screen.getByRole('button', { name: 'Analyze' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('out of memory');
  });

  it('does not analyze an empty headline', async () => {
    const loader = controlledLoader();
    const explain = vi.fn(async () => explanation);
    render(<TryPage data={data} load={loader.load} />);
    await userEvent.click(screen.getByRole('button', { name: /Download the model/ }));
    await loader.finish(fakeModel(explain));
    await userEvent.type(screen.getByRole('textbox', { name: 'Headline' }), '   ');
    expect(screen.getByRole('button', { name: 'Analyze' })).toBeDisabled();
    // A form can also be submitted without its button.
    fireEvent.submit(
      screen.getByRole('textbox', { name: 'Headline' }).closest('form') as HTMLElement
    );
    expect(explain).not.toHaveBeenCalled();
  });
});

describe('the field of each number on the Try page', () => {
  it('shows every number from its own field, and none typed', async () => {
    const { data: marked, fieldOf } = markFields(data);
    const { container } = render(<TryPage data={marked} load={vi.fn()} />);
    const fields = fieldsShown(container, fieldOf);
    expect(fields.filter((f) => f.includes('TYPED'))).toEqual([]);
    // Moving a number to another field, or typing one, changes this list.
    await expect(fields.join('\n') + '\n').toMatchFileSnapshot('fields/try.txt');
  });
});
