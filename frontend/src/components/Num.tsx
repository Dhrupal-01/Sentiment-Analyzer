import { plain } from '../lib/format';

/**
 * A number of the site data, as the page shows it. The element keeps the exact value it
 * shows, so a test can check that each number on a page is a value of the data and that its
 * text is that value written in one of the site's formats (src/test/numbers.ts).
 */
export function Num({ value, as = plain }: { value: number; as?: (x: number) => string }) {
  return <span data-n={String(value)}>{as(value)}</span>;
}

/** Text taken whole from the site data, such as a citation or a set's title. */
export function DataText({ children }: { children: string }) {
  return <span data-text="">{children}</span>;
}
