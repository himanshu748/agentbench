// Keep the original result index for details, independent of row and column order.
function addResult(rows, result, index) {
  const position = result.test_index;
  let row;
  if (Number.isInteger(position)) {
    row = rows.find(r => r.test.test_index === position);
  } else {
    // Older reports lack suite positions. Pair occurrences in recorded order,
    // never overwriting a model's earlier result for the same prompt.
    row = rows.find(r => r.test.test_index == null && r.test.category === result.category &&
      r.test.input === result.input && !r.cells.has(result.model));
  }
  if (!row) {
    row = {test: result, cells: new Map(), order: position ?? rows.length};
    rows.push(row);
    rows.sort((a, b) => a.order - b.order);
  }
  row.cells.set(result.model, index);
  return row;
}

function resultRows(results) {
  const rows = [];
  results.forEach((result, index) => addResult(rows, result, index));
  return rows;
}
