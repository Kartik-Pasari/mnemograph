const $ = selector => document.querySelector(selector);
const statusLine = $('[role=status]');
const mode = $('select');
const form = $('form');

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

async function request(url, body) {
  const response = await fetch(url, body && {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
  });
  const data = await response.json();
  if (!response.ok) throw Error(data.message || 'Request failed');
  return data;
}

function render(graph, result) {
  const names = new Map(graph.nodes.map(n => [n.id, n.canonical_name]));
  const label = id => (names.get(id) || 'Entity') + ' · ' + id;
  function edge(step, active) {
    const row = document.createElement('div');
    row.className = active ? 'edge active' : 'edge';
    row.append(element('b', label(step.source)),
      element('small', step.predicate + ' → [' + step.chunk_id + ']'),
      element('b', label(step.target)));
    return row;
  }

  function select(hit) {
    const trace = hit?.trace;
    const path = $('#path');
    path.replaceChildren();
    if (trace) {
      path.append(element('strong', 'Seed [' + trace.seed.chunk_id + '] ' + trace.seed.source_key));
      trace.path.forEach((step, i) => {
        const support = trace.support[i];
        path.append(edge(step, true), element('small',
          (step.reverse ? 'Walked backward' : 'Walked forward') + ' · ' +
          support.source_key + ' r' + support.revision + ' · ' + support.text));
      });
    } else {
      path.textContent = 'No graph vote. Use hybrid or dense_graph with cached MiniLM for paths.';
    }
    const highlighted = new Set(trace?.path.map(s => s.relation_id));
    const map = $('#graph');
    map.replaceChildren(element('small', graph.truncated ? 'Partial view · first 40 nodes / edges' : 'All supported edges'));
    const linked = new Set();
    for (const step of graph.edges) {
      linked.add(step.source).add(step.target);
      map.append(edge(step, highlighted.has(step.relation_id)));
    }
    for (const id of names.keys()) if (!linked.has(id)) map.append(element('p', label(id)));
    if (!names.size) map.textContent = 'No extracted entities yet.';
    for (const button of $('#hits').children)
      button.setAttribute('aria-pressed', button.value === String(hit?.rank));
  }

  statusLine.textContent = 'Generation ' + graph.generation + ' · ' + graph.nodes.length + ' entities shown';
  if (result) {
    if (result.graph_truncated.length) statusLine.textContent += ' · Caps: ' + result.graph_truncated.join(', ');
    $('#hits').replaceChildren();
    for (const hit of result.hits) {
      const button = document.createElement('button');
      button.value = hit.rank;
      const ranks = ['lexical','dense','graph'].filter(key => hit[key]).map(key => key + ' #' + hit[key].rank);
      button.append(element('strong', '#' + hit.rank + ' · ' + hit.source_key + ' r' + hit.revision + ' [' + hit.chunk_id + ']'),
        element('span', hit.text), element('small', ranks.join(' · ') + ' · RRF ' + hit.fused_score.toFixed(4)));
      button.onclick = () => select(hit);
      $('#hits').append(button);
    }
    if (!result.hits.length) $('#hits').textContent = 'No matching evidence.';
  }
  select(result?.hits[0]);
}

async function refresh(event) {
  event?.preventDefault();
  if ($('form button').disabled) return;
  $('form button').disabled = true;
  try {
    if (!event && (await request('/health')).dense_enabled) {
      for (const name of ['hybrid','dense_graph','dense_lexical','dense']) mode.add(new Option(name, name));
      mode.value = 'hybrid';
    }
    const result = event && await request('/v1/recall', {query: $('input').value, mode: mode.value});
    const graph = await request('/v1/graph');
    if (result && result.generation !== graph.generation) throw Error('Memory changed. Search again.');
    render(graph, result);
  } catch (error) {
    statusLine.textContent = error.message;
    for (const id of ['#hits', '#graph', '#path']) $(id).replaceChildren();
  } finally {
    $('form button').disabled = false;
  }
}
form.onsubmit = refresh;
refresh();
