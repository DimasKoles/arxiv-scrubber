// Draws the analytics charts with the vendored ECharts from the JSON block next to each chart container. The block is only
// parsed, never evaluated, and carries counts, days, category codes and claim labels; text is escaped in every tooltip.
(() => {
  const root = document.documentElement;
  const charts = new Set();
  const cssColor = (name) => getComputedStyle(root).getPropertyValue(name).trim();

  const palette = (shape) =>
    shape === "stacked"
      ? ["--color-verdict-supports", "--color-verdict-contradicts", "--color-verdict-extends"].map(cssColor)
      : ["--color-border", "--color-primary", "--color-warning"].map(cssColor);

  // Only same-origin paths are followed; anything else in the data is ignored.
  const localPath = (href) => (typeof href === "string" && /^\/(?!\/)/.test(href) ? href : null);

  const tooltip = (params) => {
    const rows = Array.isArray(params) ? params : [params];
    const encode = echarts.format.encodeHTML;
    const lines = rows.map((row) => `${row.marker}${encode(String(row.seriesName))}: ${encode(String(row.value))}`);
    return [encode(String(rows[0].name)), ...lines].join("<br>");
  };

  const buildOption = (data) => {
    const text = cssColor("--color-text");
    const line = cssColor("--color-border");
    const grid = cssColor("--color-surface-muted");
    const horizontal = data.shape === "horizontal";
    const labels = { type: "category", data: data.points, inverse: horizontal, axisLabel: { color: text }, axisLine: { lineStyle: { color: line } } };
    const counts = { type: "value", minInterval: 1, axisLabel: { color: text }, splitLine: { lineStyle: { color: grid } } };
    const zoomed = !horizontal && data.points.length > 30;
    return {
      backgroundColor: "transparent",
      color: palette(data.shape),
      textStyle: { color: text },
      aria: { enabled: true, decal: { show: true } },
      legend: { data: data.series, textStyle: { color: text } },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, formatter: tooltip },
      grid: { containLabel: true, left: 8, right: 16, top: 40, bottom: zoomed ? 56 : 8 },
      xAxis: horizontal ? counts : labels,
      yAxis: horizontal ? labels : counts,
      dataZoom: zoomed ? [{ type: "inside" }, { type: "slider", textStyle: { color: text } }] : [],
      series: data.series.map((name, index) => ({
        type: "bar",
        name,
        stack: data.shape === "stacked" ? "total" : undefined,
        data: data.values.map((row) => row[index]),
        emphasis: { focus: "series" },
      })),
    };
  };

  const draw = (container) => {
    const block = document.getElementById(`chart-data-${container.dataset.chart}`);
    if (!block) return;
    const data = JSON.parse(block.textContent);
    container.hidden = false;
    if (data.shape === "horizontal") container.style.height = `${6 + data.points.length * 2}rem`;
    const chart = echarts.init(container, null, { renderer: "svg" });
    chart.setOption(buildOption(data));
    chart.on("click", (event) => {
      const href = localPath((data.links[event.dataIndex] || [])[event.seriesIndex]);
      if (href) window.location.assign(href);
    });
    charts.add(chart);
  };

  const render = () => {
    charts.forEach((chart) => {
      if (!chart.getDom().isConnected) {
        chart.dispose();
        charts.delete(chart);
      }
    });
    document.querySelectorAll(".chart-canvas").forEach((container) => {
      if (!echarts.getInstanceByDom(container)) draw(container);
    });
  };

  render();
  document.body.addEventListener("htmx:afterSettle", render);
  window.addEventListener("resize", () => charts.forEach((chart) => chart.resize()));
})();
