/* global Plotly */
(() => {
  "use strict";
  const root = document.getElementById("experiment-dashboard");
  const data = JSON.parse(
    document.getElementById("dashboard-data").textContent,
  );
  const $ = (name) => root.querySelector(`[data-${name}]`);
  const months = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
  ];
  const number = (value) => {
    if (value === null || value === undefined) return "Unavailable";
    const numeric = Number(value);
    if (
      numeric !== 0 &&
      (Math.abs(numeric) < 0.0001 || Math.abs(numeric) >= 1e6)
    )
      return numeric.toExponential(2);
    return numeric.toLocaleString("en-GB", { maximumSignificantDigits: 4 });
  };
  const escape = (value) =>
    String(value).replace(
      /[&<>"']/g,
      (char) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[char],
    );
  const dayTime = (day) => Date.parse(`${day}T00:00:00Z`);
  const monthDay = (year, month, day) =>
    `${year}-${String(month + 1).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
  const byDay = new Map();
  data.samples.forEach((sample, index) => {
    if (!byDay.has(sample.date)) byDay.set(sample.date, []);
    byDay.get(sample.date).push(index);
  });
  const defaultField =
    data.fields.find((field) => field.key === data.defaultField) ||
    data.fields.find(
      (field) => field.type === "numeric" && field.key !== "since_begin",
    ) ||
    data.fields[0];
  const initial = data.taxa.length
    ? (data.taxa[0].violations[0] ??
      Math.min(data.boundaries[1], data.samples.length - 1))
    : 0;
  const state = {
    view: data.initialView,
    index: initial,
    month: data.samples[initial].date.slice(0, 7),
    taxon: 0,
    field: defaultField ? defaultField.key : null,
  };
  const selectedSample = () => data.samples[state.index];
  const selectedTaxon = () => data.taxa[state.taxon];
  const selectedField = () =>
    data.fields.find((field) => field.key === state.field);
  const activeSelection = () =>
    state.view === "results" || selectedSample().date.startsWith(state.month);
  let sharedRange = null;
  let viewRevision = 0;
  function clearRange() {
    sharedRange = null;
    viewRevision++;
  }
  let synchronizing = false;
  const phase = (index) =>
    !data.boundaries
      ? "Observation"
      : index < data.boundaries[0]
        ? "Training"
        : index < data.boundaries[1]
          ? "Validation"
          : "Test";

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }
  function details(host, fields, sample) {
    host.replaceChildren();
    if (!fields.length) {
      host.append(node("div", "empty", "No raw metadata available."));
      return;
    }
    fields.forEach((field) => {
      const row = node(
        "div",
        `detail-row${field.key === state.field ? " active" : ""}`,
      );
      const value = sample.metadata[field.key];
      const label = node("dt", "", field.label);
      label.setAttribute("title", field.key);
      row.append(
        label,
        node(
          "dd",
          "",
          value === null
            ? "Missing"
            : `${field.type === "numeric" ? number(value) : value}${field.unit ? ` ${field.unit}` : ""}`,
        ),
      );
      host.append(row);
    });
  }
  function choose(index) {
    if (!Number.isInteger(index) || !data.samples[index]) return;
    if (
      sharedRange &&
      (Date.parse(data.samples[index].time) < Date.parse(sharedRange[0]) ||
        Date.parse(data.samples[index].time) > Date.parse(sharedRange[1]))
    )
      clearRange();
    if (
      state.view === "input" &&
      data.samples[index].date.slice(0, 4) !== state.month.slice(0, 4)
    )
      clearRange();
    state.index = index;
    state.month = selectedSample().date.slice(0, 7);
    render();
  }
  function showError(error) {
    $("error").hidden = false;
    $("error").textContent =
      `The dashboard could not complete this action: ${error.message}`;
  }
  function colors() {
    const probe = node("span");
    probe.hidden = true;
    root.append(probe);
    const result = {};
    for (const key of [
      "paper",
      "ink",
      "quiet",
      "line",
      "teal",
      "amber",
      "violet",
      "band",
      "phase-train",
      "phase-val",
      "phase-test",
    ]) {
      probe.style.color = `var(--${key})`;
      result[key] = getComputedStyle(probe).color;
    }
    probe.remove();
    return result;
  }
  function extent() {
    if (state.view === "input") {
      const year = Number(state.month.slice(0, 4));
      return [Date.UTC(year, 0, 1), Date.UTC(year + 1, 0, 1)];
    }
    return [dayTime(data.start), dayTime(data.end) + 86400000];
  }
  function segments(indices, valid = () => true) {
    const groups = [];
    let current = [];
    for (const index of indices) {
      if (!valid(index)) {
        if (current.length) groups.push(current);
        current = [];
        continue;
      }
      if (
        current.length &&
        Date.parse(data.samples[index].time) -
          Date.parse(data.samples[current[current.length - 1]].time) >
          data.maxGapDays * 86400000
      ) {
        groups.push(current);
        current = [];
      }
      current.push(index);
    }
    if (current.length) groups.push(current);
    return groups;
  }
  function layout(c, title) {
    return {
      title: { text: escape(title), x: 0.04, font: { size: 14 } },
      font: { family: "Arial, sans-serif", size: 12, color: c.ink },
      paper_bgcolor: c.paper,
      plot_bgcolor: c.paper,
      margin: { l: 72, r: 24, t: 76, b: 80 },
      xaxis: {
        type: "date",
        range:
          sharedRange || extent().map((time) => new Date(time).toISOString()),
        gridcolor: c.line,
        zeroline: false,
      },
      yaxis: {
        gridcolor: c.line,
        zeroline: false,
        tickformat: ".4~g",
        rangemode: "tozero",
      },
      legend: { orientation: "h", x: 0, y: -0.2, font: { size: 11 } },
      hovermode: "closest",
      uirevision: `${viewRevision}-${state.view}-${state.month.slice(0, 4)}-${state.taxon}-${state.field}`,
      shapes: activeSelection()
        ? [
            {
              type: "line",
              xref: "x",
              yref: "paper",
              x0: selectedSample().time,
              x1: selectedSample().time,
              y0: 0,
              y1: 1,
              line: { color: c.teal, dash: "dot", width: 1 },
            },
          ]
        : [],
    };
  }
  function plot(host, traces, figure) {
    host.style.height = `${figure.height}px`;
    const version = (host.dashboardVersion || 0) + 1;
    host.dashboardVersion = version;
    return Plotly.react(host, traces, figure, {
      responsive: true,
      displaylogo: false,
      toImageButtonOptions: {
        format: "svg",
        filename: "experiment-figure",
        width: 1200,
        height: 650,
      },
    })
      .then(() => {
        if (host.dashboardVersion !== version) return;
        host.removeAllListeners("plotly_click");
        host.on("plotly_click", (event) => {
          if (event.points && event.points[0])
            choose(event.points[0].customdata);
        });
        host.removeAllListeners("plotly_relayout");
        host.on("plotly_relayout", (event) => {
          if (synchronizing) return;
          if (event["xaxis.autorange"])
            sharedRange = extent().map((time) => new Date(time).toISOString());
          else if (
            event["xaxis.range[0]"] !== undefined &&
            event["xaxis.range[1]"] !== undefined
          )
            sharedRange = [event["xaxis.range[0]"], event["xaxis.range[1]"]];
          else if (event["xaxis.range"]) sharedRange = event["xaxis.range"];
          else return;
          if (state.view !== "results") return;
          const other = host === $("chart") ? $("results-chart") : $("chart");
          if (!other._fullLayout) return;
          synchronizing = true;
          Promise.all(
            [host, other].map((element) =>
              Plotly.relayout(element, {
                "xaxis.range": sharedRange,
                "xaxis.autorange": false,
              }),
            ),
          )
            .catch(showError)
            .finally(() => {
              synchronizing = false;
            });
        });
      })
      .catch(showError);
  }
  function scatter(indices, values, name, color, extra = {}) {
    return {
      type: "scatter",
      mode: indices.length === 1 ? "markers" : "lines",
      name,
      x: indices.map((index) => data.samples[index].time),
      y: indices.map((index) => values[index]),
      customdata: indices,
      text: indices.map((index) => escape(data.samples[index].id)),
      line: { color, width: 1.8 },
      marker: { color, size: 5 },
      connectgaps: false,
      hovertemplate: "%{text}<br>%{y:.4g}<extra>%{fullData.name}</extra>",
      ...extra,
    };
  }
  function renderNavigation() {
    $("input-panel").hidden = state.view !== "input";
    $("results-panel").hidden = state.view !== "results";
    root.querySelectorAll("[data-view]").forEach((button) => {
      button.disabled = button.dataset.view === "results" && !data.taxa.length;
      button.setAttribute(
        "aria-pressed",
        String(button.dataset.view === state.view),
      );
    });
  }
  function renderCoverage() {
    $("coverage").replaceChildren();
    $("coverage-guide").textContent =
      `Distinct dates · guide: at least ${data.minimum}/full month`;
    const first = Number(data.start.slice(0, 4)),
      last = Number(data.end.slice(0, 4));
    for (let year = first; year <= last; year++) {
      const row = node("div", "year-row");
      row.append(node("div", "year-label", String(year)));
      const calendar = node("div", "months");
      for (let month = 0; month < 12; month++) {
        const key = `${year}-${String(month + 1).padStart(2, "0")}`;
        const firstDay = monthDay(year, month, 1);
        const lastDay = monthDay(
          year,
          month,
          new Date(Date.UTC(year, month + 1, 0)).getUTCDate(),
        );
        const outside = lastDay < data.start || firstDay > data.end;
        const partial =
          !outside && (firstDay < data.start || lastDay > data.end);
        const dates = [...byDay.keys()].filter((day) => day.startsWith(key));
        const low = !outside && !partial && dates.length < data.minimum;
        const button = node(
          "button",
          `month${low ? " low" : ""}${partial ? " partial" : ""}`,
        );
        button.type = "button";
        button.disabled = outside;
        button.setAttribute("aria-pressed", String(state.month === key));
        button.setAttribute(
          "aria-label",
          `${months[month]} ${year}: ${outside ? "outside sampling span" : `${dates.length} sampling dates${partial ? ", partial month" : low ? ", below guide" : ""}`}`,
        );
        button.setAttribute("data-focus", `month-${key}`);
        button.append(
          node("span", "", months[month].slice(0, 3)),
          node(
            "strong",
            "",
            outside ? "—" : `${dates.length}${partial ? "†" : low ? "*" : ""}`,
          ),
        );
        button.addEventListener("click", () => {
          if (state.month.slice(0, 4) !== String(year)) clearRange();
          state.month = key;
          if (dates.length) state.index = byDay.get(dates[0])[0];
          render();
        });
        calendar.append(button);
      }
      row.append(calendar);
      $("coverage").append(row);
    }
  }
  function renderCalendar() {
    const [year, monthNumber] = state.month.split("-").map(Number),
      month = monthNumber - 1;
    $("month-title").textContent = `${months[month]} ${year}`;
    const count = [...byDay.keys()].filter((day) =>
      day.startsWith(state.month),
    ).length;
    $("month-count").textContent = `${count} distinct sampling dates`;
    const calendar = $("calendar");
    calendar.replaceChildren();
    const offset = (new Date(Date.UTC(year, month, 1)).getUTCDay() + 6) % 7;
    for (let index = 0; index < offset; index++) calendar.append(node("span"));
    const days = new Date(Date.UTC(year, month + 1, 0)).getUTCDate();
    for (let day = 1; day <= days; day++) {
      const key = monthDay(year, month, day),
        indices = byDay.get(key) || [];
      const missing =
        indices.length &&
        state.field &&
        indices.every(
          (index) => data.samples[index].metadata[state.field] === null,
        );
      const button = node(
        "button",
        `day${indices.length ? " sample" : ""}${missing ? " missing" : ""}`,
        String(day),
      );
      button.type = "button";
      button.disabled = !indices.length;
      button.setAttribute(
        "aria-pressed",
        String(selectedSample().date === key),
      );
      button.setAttribute("data-focus", `day-${key}`);
      button.setAttribute(
        "aria-label",
        key < data.start || key > data.end
          ? `${key}: outside sampling span`
          : `${key}: ${indices.length} observations${missing ? ", selected metadata missing" : ""}`,
      );
      button.addEventListener("click", () => choose(indices[0]));
      calendar.append(button);
    }
    const sample = selectedSample();
    $("input-sample").hidden = !sample.date.startsWith(state.month);
    $("empty-month").hidden = sample.date.startsWith(state.month);
    $("sample-date").textContent = new Date(
      `${sample.date}T12:00Z`,
    ).toLocaleDateString("en-GB", { dateStyle: "long", timeZone: "UTC" });
    $("sample-id").textContent = sample.id;
    details($("details"), data.fields, sample);
    const sameDay = byDay.get(sample.date);
    $("sample-picker").hidden = sameDay.length < 2;
    $("sample").replaceChildren();
    sameDay.forEach((index) => {
      const option = node("option", "", data.samples[index].id);
      option.value = String(index);
      $("sample").append(option);
    });
    $("sample").value = String(state.index);
  }
  function renderResultDetails(taxon) {
    const sample = selectedSample();
    $("result-phase").textContent =
      `Selected observation · ${phase(state.index).toLowerCase()} period`;
    $("result-date").textContent = sample.id;
    $("result-observed").textContent = number(taxon.observed[state.index]);
    $("result-predicted").textContent = number(taxon.predicted[state.index]);
    const preferred = data.fields.filter(
      (field) =>
        field.key === state.field ||
        field.key === "season" ||
        field.key === "run_date",
    );
    details(
      $("result-context"),
      preferred.length ? preferred : data.fields.slice(0, 4),
      sample,
    );
    $("mae").textContent = number(taxon.test_mae);
    $("rmse").textContent = number(taxon.test_rmse);
    $("violation-count").textContent = taxon.interval_count
      ? `${taxon.violations.length} / ${taxon.interval_count}`
      : "Unavailable";
    $("metric-scope").textContent =
      `${taxon.label} (${taxon.key}) · test period only · MAE/RMSE: ${data.unit}`;
    $("table-count").textContent = taxon.interval_count
      ? `${taxon.interval_count} test observations with intervals`
      : "No usable test intervals available";
    const body = $("anomaly-rows");
    body.replaceChildren();
    if (!taxon.violations.length) {
      const row = node("tr"),
        cell = node(
          "td",
          "",
          taxon.interval_count
            ? "No interval violations for this taxon."
            : "Intervals are unavailable; no violation assessment was made.",
        );
      cell.setAttribute("colspan", "4");
      row.append(cell);
      body.append(row);
    }
    taxon.violations.forEach((index) => {
      const row = node("tr", index === state.index ? "selected" : "");
      const dateCell = node("td"),
        button = node("button", "date-link", data.samples[index].id);
      button.setAttribute("data-focus", `anomaly-${index}`);
      button.type = "button";
      button.setAttribute("aria-pressed", String(index === state.index));
      button.addEventListener("click", () => choose(index));
      dateCell.append(button);
      row.append(dateCell);
      row.append(
        node("td", "", number(taxon.observed[index])),
        node(
          "td",
          "",
          `${number(taxon.lower[index])}–${number(taxon.upper[index])}`,
        ),
        node(
          "td",
          "direction",
          taxon.observed[index] > taxon.upper[index] ? "Above" : "Below",
        ),
      );
      body.append(row);
    });
  }
  function renderResults(c) {
    if (!data.taxa.length || state.view !== "results") return;
    const taxon = selectedTaxon();
    renderResultDetails(taxon);
    const indices = data.samples.map((_, index) => index),
      traces = [];
    const intervalGroups = segments(
      indices,
      (index) => taxon.lower[index] !== null,
    );
    intervalGroups.forEach((group, index) => {
      if (group.length === 1) {
        const i = group[0],
          midpoint = (taxon.lower[i] + taxon.upper[i]) / 2;
        traces.push({
          type: "scatter",
          mode: "markers",
          name: "Ensemble interval",
          legendgroup: "interval",
          showlegend: index === 0,
          x: [data.samples[i].time],
          y: [midpoint],
          customdata: [i],
          marker: { size: 0 },
          error_y: {
            type: "data",
            symmetric: false,
            array: [taxon.upper[i] - midpoint],
            arrayminus: [midpoint - taxon.lower[i]],
            color: c.violet,
            width: 5,
          },
          hovertemplate: `${escape(data.samples[i].id)}<br>Interval: ${number(taxon.lower[i])}–${number(taxon.upper[i])}<extra></extra>`,
        });
        return;
      }
      traces.push(
        scatter(group, taxon.upper, "Upper bound", c.band, {
          showlegend: false,
          legendgroup: "interval",
          line: { width: 0 },
          hoverinfo: "skip",
        }),
      );
      traces.push(
        scatter(group, taxon.lower, "Ensemble interval", c.band, {
          showlegend: index === 0,
          legendgroup: "interval",
          fill: "tonexty",
          fillcolor: c.band,
          line: { width: 0 },
          hoverinfo: "skip",
        }),
      );
    });
    segments(indices).forEach((group, index) =>
      traces.push(
        scatter(group, taxon.observed, "Observed", c.ink, {
          mode: "lines+markers",
          legendgroup: "observed",
          showlegend: index === 0,
          marker: { size: 5 },
          line: { color: c.quiet, width: 1 },
        }),
      ),
    );
    const phases = [0, ...data.boundaries, indices.length];
    let modelLegend = false;
    for (let part = 0; part < 3; part++) {
      segments(indices.slice(phases[part], phases[part + 1])).forEach(
        (group) => {
          traces.push(
            scatter(group, taxon.predicted, "Saved-model prediction", c.teal, {
              legendgroup: "prediction",
              showlegend: !modelLegend,
            }),
          );
          modelLegend = true;
        },
      );
    }
    segments(indices, (index) => taxon.mean[index] !== null).forEach(
      (group, index) =>
        traces.push(
          scatter(group, taxon.mean, "Interval ensemble mean", c.violet, {
            legendgroup: "mean",
            showlegend: index === 0,
            line: { color: c.violet, dash: "dash", width: 1.8 },
          }),
        ),
    );
    if (taxon.violations.length)
      traces.push(
        scatter(taxon.violations, taxon.observed, "Outside interval", c.amber, {
          mode: "markers",
          marker: { symbol: "x", size: 10, color: c.amber },
        }),
      );
    const figure = layout(c, `${taxon.label} (${taxon.key}) — ${data.unit}`);
    figure.height = 420;
    figure.annotations = [];
    const total = data.samples.length;
    const times = data.samples.map((sample) => Date.parse(sample.time));
    const boundaries = [
      extent()[0],
      ...data.boundaries.map((index) =>
        index === 0
          ? times[0]
          : index === total
            ? times[total - 1] + 86400000
            : (times[index - 1] + times[index]) / 2,
      ),
      extent()[1],
    ];
    ["Training", "Validation", "Test"].forEach((name, index) => {
      if (phases[index] === phases[index + 1]) return;
      const start = new Date(boundaries[index]).toISOString(),
        end = new Date(boundaries[index + 1]).toISOString();
      figure.shapes.unshift({
        type: "rect",
        xref: "x",
        yref: "paper",
        x0: start,
        x1: end,
        y0: 0,
        y1: 1,
        line: { width: 0 },
        fillcolor: c[`phase-${["train", "val", "test"][index]}`],
        layer: "below",
      });
      figure.annotations.push({
        x: new Date(
          (boundaries[index] + boundaries[index + 1]) / 2,
        ).toISOString(),
        y: 1.06,
        xref: "x",
        yref: "paper",
        text: name,
        showarrow: false,
        font: { size: 11, color: c.quiet },
      });
    });
    plot($("results-chart"), traces, figure);
  }
  function renderMetadata(c) {
    $("metadata-panel").hidden = !data.fields.length;
    if (!data.fields.length) return;
    const field = selectedField(),
      sample = selectedSample();
    $("field").value = state.field;
    $("metadata-unit").textContent =
      field.type === "numeric"
        ? field.unit || "Recorded values · units not specified"
        : `${field.type === "date" ? "Date-valued metadata" : "Categorical metadata"} · values shown at sampled observations`;
    $("reading").textContent = activeSelection()
      ? `${sample.id}: ${sample.metadata[field.key] === null ? "Missing" : sample.metadata[field.key]}`
      : "No observation selected in this month";
    $("chart-scope").textContent =
      state.view === "input"
        ? `${state.month.slice(0, 4)} · selected sample marked`
        : "Same time axis as model results · selected sample marked";
    const indices = data.samples
      .map((_, index) => index)
      .filter(
        (index) =>
          state.view !== "input" ||
          data.samples[index].date.startsWith(state.month.slice(0, 4)),
      );
    const values = data.samples.map((row) => row.metadata[field.key]);
    const figure = layout(
      c,
      `${field.label}${field.unit ? ` — ${field.unit}` : ""}`,
    );
    figure.height = 300;
    figure.xaxis.title = { text: "Sampling date / time (UTC)" };
    const traces = [];
    if (field.type === "numeric") {
      segments(indices, (index) => values[index] !== null).forEach((group) =>
        traces.push(
          scatter(group, values, field.label, c.teal, {
            mode: "lines+markers",
            showlegend: false,
            marker: { size: 6 },
          }),
        ),
      );
    } else {
      const categories = [
        ...new Set(
          indices
            .map((index) => values[index])
            .filter((value) => value !== null),
        ),
      ];
      categories.forEach((category) => {
        const group = indices.filter((i) => values[i] === category);
        traces.push(
          scatter(
            group,
            values.map((value) => (value === null ? null : escape(value))),
            escape(category),
            c.teal,
            {
              mode: "markers",
              showlegend: false,
              marker: { symbol: "square", size: 10, color: c.teal },
              hovertemplate: `%{text}<br>${escape(field.label)}: ${escape(category)}<extra></extra>`,
            },
          ),
        );
      });
      figure.height = Math.min(
        1000,
        Math.max(300, categories.length * 25 + 140),
      );
      figure.yaxis = {
        type: "category",
        categoryorder: "array",
        categoryarray: categories.map(escape),
        gridcolor: c.line,
      };
    }
    if (!traces.length)
      figure.annotations = [
        {
          text: "No recorded values for this field in the displayed period",
          showarrow: false,
          xref: "paper",
          yref: "paper",
          x: 0.5,
          y: 0.5,
        },
      ];
    plot($("chart"), traces, figure);
  }
  function render() {
    const focus =
      document.activeElement &&
      document.activeElement.getAttribute("data-focus");
    try {
      renderNavigation();
      renderCoverage();
      renderCalendar();
      const c = colors();
      renderResults(c);
      renderMetadata(c);
      if (focus) {
        const button = [...root.querySelectorAll("[data-focus]")].find(
          (element) => element.getAttribute("data-focus") === focus,
        );
        if (button) button.focus({ preventScroll: true });
      }
    } catch (error) {
      showError(error);
    }
  }
  try {
    document.title = `${data.site} — experiment dashboard`;
    $("site").textContent =
      `${data.site}${data.architecture ? ` · ${data.architecture}` : ""}`;
    $("description").textContent =
      `${data.start} to ${data.end} · ${data.samples.length} observations · ${byDay.size} distinct sampling dates`;
    $("unit").textContent = data.unit;
    data.taxa.forEach((taxon, index) => {
      const option = node("option", "", `${taxon.label} (${taxon.key})`);
      option.value = String(index);
      $("taxon").append(option);
    });
    data.fields.forEach((field) => {
      const option = node("option", "", field.label);
      option.value = field.key;
      $("field").append(option);
    });
    root.querySelectorAll("[data-view]").forEach((button) =>
      button.addEventListener("click", () => {
        state.view = button.dataset.view;
        clearRange();
        render();
      }),
    );
    $("taxon").addEventListener("change", (event) => {
      state.taxon = Number(event.target.value);
      render();
    });
    $("field").addEventListener("change", (event) => {
      state.field = event.target.value;
      render();
    });
    $("sample").addEventListener("change", (event) =>
      choose(Number(event.target.value)),
    );
    $("open-calendar").addEventListener("click", () => {
      state.view = "input";
      clearRange();
      state.month = selectedSample().date.slice(0, 7);
      render();
    });
    $("print").addEventListener("click", () => window.print());
    root.querySelectorAll("[data-export]").forEach((button) =>
      button.addEventListener("click", () => {
        const plotElement =
          button.dataset.export === "results" ? $("results-chart") : $("chart");
        const label =
          button.dataset.export === "results"
            ? selectedTaxon().label
            : selectedField().label;
        const filename = `${data.site}-${label}`.replace(/[^a-z0-9_-]+/gi, "-");
        Plotly.downloadImage(plotElement, {
          format: "svg",
          filename,
          width: 1400,
          height: 700,
        }).catch(showError);
      }),
    );
    const theme = window.matchMedia("(prefers-color-scheme: dark)");
    if (theme.addEventListener) theme.addEventListener("change", render);
    $("loading").hidden = true;
    render();
  } catch (error) {
    $("loading").hidden = true;
    showError(error);
  }
})();
