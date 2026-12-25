import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { SITE_DATA_VERSION, parseSiteData, siteDataJsonSchema } from '../data/siteData';

describe('the site data schema', () => {
  it('is exported to the JSON Schema that scripts/build_site_data.py validates against', async () => {
    // Fails, without -u, whenever the zod schema and the committed JSON Schema differ.
    await expect(siteDataJsonSchema()).toMatchFileSnapshot('../data/site-data.schema.json');
  });

  it('is versioned and closed: an unknown key or another version is refused', () => {
    const schema = JSON.parse(siteDataJsonSchema()) as {
      properties: { schema_version: { const: number } };
      additionalProperties: boolean;
    };
    expect(schema.properties.schema_version.const).toBe(SITE_DATA_VERSION);
    expect(schema.additionalProperties).toBe(false);
    expect(() => parseSiteData({ schema_version: SITE_DATA_VERSION + 1 })).toThrow(
      /does not match its schema/
    );
  });
});

describe('the committed site data', () => {
  it('matches the schema the site reads it with', () => {
    const raw: unknown = JSON.parse(
      readFileSync(resolve(__dirname, '../../public/data/site-data.json'), 'utf-8')
    );
    const data = parseSiteData(raw);
    expect(data.schema_version).toBe(SITE_DATA_VERSION);
    expect(data.models.map((m) => m.id)).toContain(data.default_model);
  });
});
