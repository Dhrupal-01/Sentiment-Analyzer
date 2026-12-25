import type { ReactNode } from 'react';
import { count, percent, plain, signed } from '../lib/format';
import { Num } from './Num';

/** A value with its interval after it; on a phone the interval goes under the value. */
export function Estimate({
  value,
  low,
  high,
  difference = false,
  digits = 3,
}: {
  value: number;
  low: number;
  high: number;
  difference?: boolean;
  digits?: number;
}) {
  const as = (x: number) => (difference ? signed(x, digits) : plain(x, digits));
  return (
    <span className="estimate">
      <span className="estimate__value">
        <Num value={value} as={as} />
      </span>{' '}
      <span className="estimate__ci">
        [<Num value={low} as={as} />, <Num value={high} as={as} />]
      </span>
    </span>
  );
}

/** A whole number of the site data, its thousands grouped. */
export function Count({ value }: { value: number }) {
  return <Num value={value} as={count} />;
}

/** A confidence level of the site data, such as 95%. */
export function Level({ value }: { value: number }) {
  return <Num value={value} as={(x) => percent(x, 0)} />;
}

export function Kind({ kind }: { kind: 'main' | 'exploratory' }) {
  return (
    <span className="tag" data-kind={kind}>
      {kind === 'main' ? 'Main' : 'Exploratory'}
    </span>
  );
}

export function Tag({ children }: { children: ReactNode }) {
  return <span className="tag">{children}</span>;
}

/**
 * A table that turns into labelled rows on a narrow screen (see .rtable in index.css): each
 * cell then shows its column's label, given as text in labels.
 */
export function ResultTable({
  caption,
  head,
  children,
}: {
  caption: string;
  head: ReactNode[];
  children: ReactNode;
}) {
  return (
    <table className="rtable">
      <caption className="visually-hidden">{caption}</caption>
      <thead>
        <tr>
          {head.map((h, i) => (
            <th key={i} scope="col">
              {h}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>{children}</tbody>
    </table>
  );
}

/** A cell that carries its column's title, for the narrow layout. */
export function Cell({
  label,
  children,
  head = false,
}: {
  label: string;
  children: ReactNode;
  head?: boolean;
}) {
  return head ? (
    <th scope="row" data-label={label}>
      {children}
    </th>
  ) : (
    <td data-label={label}>{children}</td>
  );
}
