// Read-only Node.js function. The trusted seed key is never used here.
const bundled = require('./_data/aggregate.json');
const { source: _source, ...tables } = bundled;

function validSnapshot(payload) {
  if (!payload || Object.keys(payload).length !== Object.keys(tables).length) return false;
  return Object.entries(tables).every(([name, reference]) => {
    const rows = payload[name];
    if (!Array.isArray(rows) || rows.length !== reference.length) return false;
    const fields = Object.keys(reference[0]);
    const categories = fields.filter(k => typeof reference[0][k] === 'string' || k === 'fold');
    const identity = row => JSON.stringify(categories.map(k => row[k]));
    const allowed = new Set(reference.map(identity));
    return rows.every(row => row && Object.keys(row).length === fields.length &&
      allowed.delete(identity(row)) && fields.every(k =>
        typeof reference[0][k] === 'string' ? typeof row[k] === 'string' : Number.isFinite(row[k])));
  });
}

async function readSupabase() {
  const url = (process.env.SUPABASE_URL || '').trim().replace(/\/+$/, '');
  const key = process.env.SUPABASE_PUBLISHABLE_KEY || process.env.SUPABASE_ANON_KEY;
  if (!key || !/^https:\/\/[a-z0-9-]+\.supabase\.co$/.test(url)) return null;
  const headers = { apikey: key };
  if (!key.startsWith('sb_publishable_')) {
    const claims = JSON.parse(Buffer.from(key.split('.')[1], 'base64url').toString());
    if (claims.role !== 'anon') return null;
    headers.Authorization = 'Bearer ' + key;
  }
  const response = await fetch(url + '/rest/v1/milktea_results?id=eq.milktea-v1&select=payload&limit=1',
    { headers, signal: AbortSignal.timeout(3500), redirect: 'error' });
  if (!response.ok) return null;
  const rows = await response.json();
  const payload = rows[0]?.payload;
  return validSnapshot(payload) ? { source: 'supabase', ...payload } : null;
}

module.exports = async function handler(req, res) {
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  if (req.method !== 'GET') {
    res.setHeader('Allow', 'GET');
    res.statusCode = 405;
    return res.end(JSON.stringify({ error: 'GET only' }));
  }
  const result = await readSupabase().catch(() => null);
  res.setHeader('Cache-Control', result ? 'public, max-age=0, s-maxage=60' : 'no-store');
  res.statusCode = 200;
  return res.end(JSON.stringify(result || bundled));
};
