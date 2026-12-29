(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const root = document.documentElement;
  const snap = $("snapshot");
  let data = snap ? JSON.parse(snap.textContent) : null;
  let page = "overview",
    signal = "decode_tps",
    selected = null,
    hover = null,
    paused = false,
    requesting = false;
  const dark = window.matchMedia("(prefers-color-scheme:dark)");
  root.dataset.theme = dark.matches ? "dark" : "light";
  const number = (v, digits = 0) =>
    Number.isFinite(v)
      ? v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits })
      : "—";
  const fmt = (v, unit = " s", d = 2) => (Number.isFinite(v) ? number(v, d) + unit : "—");
  const MiB = (v) => fmt(v, " MiB", 1);
  const fraction = (p) => (p > 99.994 && p < 100 ? "&lt;100" : number(p, p >= 99.95 && p < 100 ? 2 : 1));
  const percent = (p) => (Number.isFinite(p) ? fraction(p) + "%" : "—");
  const pct = (r) => (r.input > 0 && r.reused != null ? (100 * r.reused) / r.input : null);
  // Count a request only when its final usage is known. In particular, a
  // disconnected client can disappear halfway through a long prefill.
  const newInput = (r) => r.status === 200 && Number.isFinite(r.input) && r.input > 0 && Number.isFinite(r.reused) &&
    r.reused >= 0 && r.reused <= r.input ? r.input - r.reused : null;
  const sum = (rows, k) => rows.reduce((s, r) => s + (r[k] || 0), 0);
  const ratio = (a, b) => (b ? (100 * a) / b : null);
  const local = (t) =>
    Number.isFinite(t)
      ? new Date(t * 1000).toLocaleTimeString("zh-CN", {
          hour12: false,
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
        })
      : "";
  const label = (n) => "#" + String(n).padStart(3, "0");
  // Older offline records have no queue clock. Never count a missing wait as
  // zero or splice the two definitions of TTFT into a single time series.
  const hasWait = (rows) => {
    if (data.info.benchmark) return false; // No queue in direct engine benchmarks.
    const timed = rows.filter((r) => Number.isFinite(r.ttft_s));
    return timed.length > 0 && timed.every((r) => Number.isFinite(r.wait_s));
  };
  const firstToken = (r, queued) =>
    queued && Number.isFinite(r.ttft_s) ? r.ttft_s + r.wait_s : r.ttft_s;
  const median = (vs) => {
    const a = vs.filter(Number.isFinite).sort((a, b) => a - b);
    return a.length ? (a[(a.length - 1) >> 1] + a[a.length >> 1]) / 2 : null;
  };
  const nameOf = { cold: "冷前缀", append: "续接", rewind: "回退", no_match: "重算", restore: "磁盘恢复", aligned_restart: "分块重算" };
  const stages = {
    done: "完成",
    prepare: "准备中",
    prefill: "预填充",
    decode: "生成中",
    cancelled: "已取消",
    error: "失败",
  };
  const phaseLabel = r => r.phase === "done" && r.output_limit ? "输出达上限" : stages[r.phase] || "—";
  const levels = { 1: "正常", 2: "警告", 4: "高压" };
  const axes = {
    decode_tps: ["解码速度", "tok/s", 1],
    ttft_s: ["首 token 等待", "s", 2],
    seconds: ["引擎耗时", "s", 2],
    reuse: ["复用率", "%", 1],
    new_input: ["新算输入", "token", 0],
    peak_mib: ["峰值内存", "GiB", 2],
  };
  const paths = {
    speed: "M3 17a9 9 0 1 1 18 0M12 15l5-6M11 15a1 1 0 1 0 2 0 1 1 0 0 0-2 0",
    time: "M19 13a7 7 0 1 1-14 0 7 7 0 1 1 14 0M9 2h6m-3 0v4m0 4v4l2 1m3-7 2-2",
    cache: "M4 8a8 8 0 0 1 15 2m-3-2 3 3 3-3M20 16a8 8 0 0 1-15-2m3 2-3-3-3 3",
    mem: "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  };
  function safe(s) {
    return String(s ?? "").replace(
      /[&<>"']/g,
      (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
    );
  }
  function html(id, v) {
    if ($(id).innerHTML !== v) $(id).innerHTML = v;
  }
  function stat(icon, title, main, unit, detail) {
    return `<div class="stat"><div class="metric"><svg aria-hidden="true" class="glyph" viewBox="0 0 24 24"><path d="${paths[icon]}"/></svg>${title}</div><div class="num">${main}<span class="unit">${unit}</span></div><div class="fine">${detail}</div></div>`;
  }
  function kv(rows) {
    return (
      "<dl>" +
      rows.map(([k, v]) => `<div class="kv"><dt>${safe(k)}</dt><dd>${safe(v)}</dd></div>`).join("") +
      "</dl>"
    );
  }
  function runningRows() {
    return data.current ? [...data.rows, data.current] : data.rows;
  }
  function digest() {
    const rows = data.rows.filter((r) => r.status === 200);
    timings(rows);
    const n = sum(rows, "input"),
      hits = sum(rows, "reused"),
      count = sum(rows, "output");
    const sec = sum(rows, "decode_s"),
      rate = sec ? (count - rows.length) / sec : null;
    const memory = rows.length ? Math.max(...rows.map((x) => x.peak_mib || 0)) / 1024 : null;
    const ok = rows.length, capped = sum(rows, "output_limit");
    const queued = hasWait(rows);
    html(
      "summary",
      stat("speed", "解码均速", number(rate, 1), "tok/s", number(count) + " 个输出 token") +
        stat(
          "time",
          queued ? "首字中位 · 含排队" : "首字中位 · 引擎",
          number(median(rows.map((x) => firstToken(x, queued))), 2),
          "s",
          number(ok) + " 次正常返回" + (capped ? " · " + number(capped) + " 次达上限" : "") +
            (data.rows.length !== ok ? " · " + number(data.rows.length - ok) + " 次未完成" : ""),
        ) +
        stat(
          "cache",
          "输入复用率",
          fraction(ratio(hits, n)),
          "%",
          number(hits) + " / " + number(n) + " token",
        ) +
        stat(
          "mem",
          "模型峰值内存",
          number(memory, 2),
          "GiB",
          "统一内存 " + number(data.info.hardware.memory_gib) + " GiB",
        ),
    );
    const s = data.system;
    const system = [
      ["整机 GPU", fmt(s.gpu, "%", 0)],
      ["整机换出增量", fmt(s.swap_mib, " MiB", 0)],
      [s.peak_pressure == null ? "内存压力" : "采样峰值压力", levels[s.peak_pressure ?? s.pressure] || "未知"],
      ["等待队列", number(data.waiting) + " / " + number(data.info.capacity) +
        (data.info.waiting_probes ? " + 1 预检" : "")],
      ["返回工具调用", number(sum(rows, "calls"))],
      ["图片复用", number(sum(rows, "image_hits")) + " / " + number(sum(rows, "images"))],
    ];
    if (data.info.queue_withdrawals) system.push(["排队中已取消", number(data.info.queue_withdrawals)]);
    if (data.info.standby_after || data.info.start_standby) {
      system.push(["卸载 · 唤醒", number(data.info.unloads || 0) + " · " + number(data.info.reloads || 0)]);
      if (data.info.unloads) system.push(["上次卸载释放 MLX", fmt(data.info.standby_freed_mib, " MiB", 1)]);
    }
    html("system", system.map(([k, v]) => `<span>${k}<b>${v}</b></span>`).join(""));
  }
  // A sum of request intervals is useful for comparing runs. In a busy
  // queue multiple callers can wait at once. Never call this wall time.
  function timings(completed) {
    const rows = completed.filter(r => Number.isFinite(r.ttft_s) && r.ttft_s >= 0 &&
      Number.isFinite(r.decode_s) && r.decode_s >= 0);
    const queued = hasWait(rows) && rows.every(r => r.wait_s >= 0);
    const split = rows.every(r => Number.isFinite(r.prepare_s) && r.prepare_s >= 0 && r.prepare_s <= r.ttft_s);
    const pieces = [
      ...(queued ? [["等待执行", "wait", r => r.wait_s]] : []),
      ...(split ? [["输入准备", "prepare", r => r.prepare_s]] : []),
      [split ? "预填充及首字" : "引擎首字", "prompt", r => r.ttft_s - (split ? r.prepare_s : 0)],
      ["后续解码", "generation", r => r.decode_s],
    ].map(([name, key, read]) => ({
      name, key, read, cost: rows.reduce((s, r) => s + read(r), 0),
    }));
    const total = sum(pieces, "cost");
    $("timings").hidden = !(total > 0);
    if (!(total > 0)) return;
    const heavy = pieces.reduce((a,b) => a.cost >= b.cost ? a : b);
    const slow = rows.reduce((a,b) => heavy.read(a) >= heavy.read(b) ? a : b);
    const focus = $("slowStage");
    focus.dataset.focus = slow.id;
    focus.textContent = heavy.name + "最久 " + label(slow.id) + " ↗";
    const fresh = rows.every(r => newInput(r) != null) ? rows.reduce((s, r) => s + newInput(r), 0) : null;
    $("costTotal").textContent = number(rows.length) + " 次成功请求合计 " + fmt(total) +
      (fresh == null ? "" : "  ·  实际新算 " + number(fresh) + " 个输入 token");
    html("costBar", pieces.map(p => `<i class="cost-${p.key}" style="width:${100*p.cost/total}%"></i>`).join(""));
    html("costLabels", pieces.map(p =>
      `<div><span><i class="cost-${p.key}"></i>${p.name}</span><b>${fmt(p.cost, " s", p.cost < 0.1 ? 3 : 2)}</b> ${percent(ratio(p.cost,total))}</div>`).join(""));
    $("costNote").textContent = (queued ? "等待执行可含唤醒，多条请求的等待可能重叠。" : "缺少统一的排队计时，仅统计引擎耗时。") +
      (split ? "预填充及首字含缓存恢复。" : "首字时间含输入准备。") +
      "不含客户端工具执行时间。" + (rows.length < completed.length ? "已略过缺少分段计时的请求。" : "");
  }
  const scenarios = {
    cold: "首次冷算", repeat: "完整重放", suffix: "更改末尾", control: "末尾冷算",
    open: "主任务", isolated: "其他项目", return: "回到原项目", side: "临时任务",
    resume: "恢复主任务", retry: "重试", shrink: "缩短输入",
    stage1: "阶段一", stage2: "阶段二", stage3: "阶段三", stage4: "阶段四",
    read: "读取文件", edit: "编辑文件", reply: "回复", summary: "客户端摘要",
  };
  function comparison() {
    const items = data.info.benchmark;
    $("benchmark").hidden = !items;
    if (!items) return;
    const groups = items
      .map((x) => {
        const times = (id) => median(data.rows.filter((r) => r.scenario === id).map((r) => r.seconds));
        const reference = x.scenario === "repeat" ? "cold" : "control";
        const outcomes = [
          ["生成结果逐 token 一致", number(x.matched) + " / " + number(x.count)],
          ["累计输入复用", number(x.positions) + " / " + number(x.total)],
          ["整次用时", fmt(times(reference), " s", 3) + " → " + fmt(times(x.scenario), " s", 3)],
          ["首 token 等待", fmt(x.cold_s, " s", 3) + " → " + fmt(x.warm_s, " s", 3)],
        ];
        return `<section><div class="row"><h3>${safe(scenarios[x.scenario])}</h3><strong>${x.valid ? "整次加速 " + fmt(x.overall, "×") : "不报告加速比"}</strong></div>${kv(outcomes)}</section>`;
      })
      .join("");
    html(
      "benchmark",
      `<h2>前缀复用基准 · 合成输入</h2>
    <div class="bench-grid">${groups}</div>
    <p class="note">冷算 → 复用，模型已预热。用时和配对速度比分别取中位数。输出 token 有差异、数量不足或未命中时隐藏加速比。</p>`,
    );
  }
  const decodeName = (v) =>
    v === 1 ? "单步" : v ? (data.info.model.draft_kind === "dflash" ? "DFlash 2 × " : "MTP ") + number(v) : "—";
  function meter(total, amounts) {
    const fields = amounts.map((v) => {
      const w = Number.isFinite(v) && total > 0 ? Math.max(0, Math.min(100, (100 * v) / total)) : 0;
      return '<i style="width:' + w.toFixed(3) + '%"></i>';
    });
    return '<span class="mem-meter" aria-hidden="true">' + fields.join("") + "</span>";
  }
  function projectedUse() {
    const { budget: b, policy: p } = data.info;
    const enabled = b?.layouts?.length && b.page_rows > 0;
    $("projectedUse").hidden = !enabled;
    if (!enabled) return;  // Archives made before per-model capacity reporting.
    const rows = $("planRows"), count = $("planCopies");
    const key = [data.info.id, p.context, b.page_rows].join("/");
    if (rows.dataset.run !== key) {
      rows.dataset.run = key;
      rows.max = String(Math.ceil(p.context / b.page_rows));
      rows.value = rows.max;
      count.value = "3";
    }
    const allocated = Number(rows.value) * b.page_rows, logical = Math.min(allocated, p.context);
    const copies = b.snapshot_bytes ? Number(count.value) : 0, fixed = copies * (b.snapshot_bytes || 0);
    const total = b.layouts[0].window_bytes + 5 * (b.snapshot_bytes || 0);
    const sizes = (n) => fmt(n / 1048576, " MiB", 1);
    const isHybrid = Boolean(b.snapshot_bytes);
    $("copyLabel").hidden = !isHybrid;
    $("stateCost").hidden = !isHybrid;
    $("stateCost").textContent = isHybrid ? "循环状态 · 每份 " + sizes(b.snapshot_bytes) : "";
    $("budgetHint").textContent = "预留最大输出时，建议在输入约 " + number(b.compact_hint) + " token 时交接";
    $("planValue").textContent = number(logical) + " token";
    rows.setAttribute("aria-valuetext", $("planValue").textContent);
    const bits = p.kv_bits || 16;
    html("projectedBars", b.layouts.map((v) => {
      const selected = v.bits === bits, kv = allocated * v.bytes_per_token;
      const label = number(v.bits) + " 位" + (selected ? " · 当前" : "");
      return '<div class="plan-band' + (selected ? ' chosen' : '') + '">' +
        '<strong>' + label + '</strong>' + meter(total, [kv, fixed]) +
        '<b>' + sizes(kv + fixed) + '</b><span>' + fmt(v.bytes_per_token / 1024, " KiB / token", 1) + '</span></div>';
    }).join(""));
    const active = b.layouts.find(v => v.bits === bits);
    const park = p.hot_mib && active?.one_parked_prefix != null ?
      " 当前精度下，若闲置池只放一个分支，最多约 " + number(active.one_parked_prefix) + " 个位置，实际取决于可恢复边界。" : "";
    const detail = b.snapshot_bytes == null ? "循环状态大小未知，仅计注意力。" : "";
    $("budgetNote").textContent = "拖动只改变估算。按 " + number(b.page_rows) +
      " 个位置对齐，不含权重、闲置分支与工作区。量化分组大小 " + number(b.group || 64) + "，低于 16 位可能损失精度。" + detail + park;
  }
  $("planRows").addEventListener("input", projectedUse);
  $("planCopies").addEventListener("change", projectedUse);
  function memoryView() {
    projectedUse();
    const plan = data.info.policy, rows = runningRows(), ctx = plan.context;
    const completed = data.rows.filter((r) => r.status === 200);
    const r = rows.findLast((v) => Number.isFinite(v.input));
    const snapshot = data.info.resident;
    const cache = snapshot || completed.findLast((v) => Number.isFinite(v.cache_mib));
    const used = r && r.input, cap = r && r.requested_output;
    const work = completed.map(newInput).filter(Number.isFinite);
    const prefilled = work.length ? work.reduce((a, b) => a + b, 0) : null;
    html("windowUse",
      "<h2>输入与输出预算" + (r ? " · " + label(Number(r.id)) : "") + "</h2>" +
      '<div class="amount">' + number(used) + '<span class="unit"> / ' + number(ctx) + " token</span></div>" +
      meter(ctx,[r?.reused, used - (r?.reused || 0), cap]) +
      kv([
        ["精确复用 · 新计算", number(r?.reused) + " · " + number(used - (r?.reused || 0))],
        ...(r?.tokenizer_reused ? [["CPU 跳过分词", number(r.tokenizer_reused) + " token"]] : []),
        ["预留输出 · 剩余位置", number(cap) + " · " + number(r?.headroom)],
        ["工具摘录策略", plan.compact_tools ? "已启用" : "关闭"],
        ["记录内摘录次数 · 当次节省合计", number(sum(completed, "compacted")) + " · " + number(sum(completed, "saved_tokens"))],
        ["记录内新算输入", number(prefilled) + " token"],
        ["窗口不足", number(sum(data.rows, "context_full")) + " 次"],
        ["达到输出上限 · 未解析工具批次", number(sum(completed, "output_limit")) + " · " + number(sum(completed, "tool_rejected"))],
      ]));
    const visual = cache?.visual_mib || 0;
    const active = cache?.cache_mib + visual, idle = cache?.idle_mib || 0;
    const resets = data.info.cache_resets || 0;
    const freed = (data.info.expiry_evicted_mib || 0) + (data.info.pressure_evicted_mib || 0);
    const when = ["standby", "headroom"].includes(data.state) ? "权重未驻留" : snapshot ? (data.current ? "本轮开始前" : (snap ? "记录结束时" : "最近一次空闲")) :
      (cache ? label(Number(cache.id)) + " 完成时" : "");
    html("residentUse",
      "<h2>缓存分配" + (when ? " · " + when : "") + "</h2>" +
      '<div class="amount">' + number(active + idle, 1) + '<span class="unit"> MiB</span></div>' +
      (cache && cache.kv_mib == null ? '<p class="note">本次只记录了缓存合计，未分项。</p>' :
        meter(active + idle, [cache?.kv_mib, cache?.recurrent_mib, idle, visual]) +
        '<div class="mem-key"><span>注意力 KV</span><span>循环状态</span><span>闲置分支</span>' + (visual ? '<span>图像特征</span>' : '') + '</div>') +
      kv([
        ["注意力精度", plan.kv_bits && plan.kv_bits < 16 ? number(plan.kv_bits) + " 位 · 有损 · 每组 " + number(plan.kv_group || 64) + (plan.grouped_kv ? " · 共享读 KV" : "") : "模型原生精度"],
        ["注意力 KV · 已分配位置", MiB(cache?.kv_mib) + " · " + number(cache?.kv_capacity)],
        ["循环状态 · 快照数", MiB(cache?.recurrent_mib) + " · " + number(cache?.checkpoints)],
        ...(visual ? [["图像特征及网格", MiB(visual)]] : []),
        ...(cache?.park_anchor ? [["切换时可保留边界", number(cache.park_anchor) + " token"]] : []),
        ["闲置分支 · 预算", plan.hot_mib ? MiB(idle) + " / " + MiB(plan.hot_mib) : "关闭"],
        ["分支命中 · 驱逐", number(sum(completed,"hot_hit")) + " · " + number(cache?.evictions || 0)],
        ["SSD 恢复位置", data.info.ssd_mib ? number(sum(completed, "disk_hits")) : "关闭"],
        ...(data.info.ssd_step ? [["增量写入间隔", number(data.info.ssd_step) + " token"]] : []),
        ["进程内清空 · 退让及过期回收", number(resets) + " · " + MiB(freed)],
        ...(data.info.unloads ? [
          ["最近卸载释放 · 剩余 MLX", MiB(data.info.standby_freed_mib) + " · " + MiB(data.info.standby_active_mib)],
          ...(data.info.last_park ? [
            ["上次卸载原因 · 压力待机总数", ({idle: "闲置", warning: "持续告警", swap: "换出增长", reserve: "让出预留内存"})[data.info.last_park] + " · " + number(data.info.pressure_parks || 0) + " 次"],
          ] : []),
        ] : []),
        ...(data.info.start_standby || data.info.standby_after ? [
          ["待机期间 CPU 计数", number(data.info.standby_counts || 0) + " 次"],
          ["唤醒内存下限 · 拒绝次数", MiB(data.info.wake_floor_mib) + " · " + number(data.info.wake_refusals || 0)],
          ["加载前拦截超窗", number(data.info.wake_overflows || 0) + " 次"],
          ...(data.info.last_wake_floor_mib ? [["最近请求的唤醒下限", MiB(data.info.last_wake_floor_mib)]] : []),
        ] : []),
        ...(data.info.host_reuses ? [["唤醒时沿用分词器", number(data.info.host_reuses) + " 次"]] : []),
        ...(data.info.counter_ready_s != null ? [
          ["启动 CPU 计数", fmt(data.info.counter_ready_s, " s", 2)],
        ] : []),
        ...(data.system.swap_recent_mib == null ? [] : [
          ["近 8 秒整机换出 · 峰值", MiB(data.system.swap_recent_mib) + " · " + MiB(data.info.peak_swap_8s_mib || 0)],
        ]),
      ]));
    const recent = rows.slice(-40).reverse();
    $("memoryRange").textContent = "最近 " + recent.length + " 次 · 点击查看明细";
    const markup = recent.map((q) => {
      const id = Number(q.id), known = Number.isFinite(q.input);
      const notes = [];
      if (data.info.study && scenarios[q.scenario]) notes.push(scenarios[q.scenario]);
      if (q.handoff) notes.push("交接后");
      if (q.restart) notes.push("新会话");
      if (data.info.study?.native) notes.push(q.has_ticket ? "输入有工单号" : "输入无工单号");
      if (q.context_full) notes.push("超窗");
      else if (q.memory_refused) notes.push("内存余量不足");
      else if (q.status >= 400) notes.push("未完成");
      if (q.output_limit) notes.push("输出用尽");
      if (q.tool_rejected) notes.push("工具未解析");
      if (q.tool_errors) notes.push("历史含 " + number(q.tool_errors) + " 条工具报错");
      if (q.failed_rounds) notes.push("连续 " + number(q.failed_rounds) + " 轮工具全部报错");
      if (q.identical_rounds) notes.push("工具调用和回执连续 " + number(q.identical_rounds) + " 轮相同");
      else if (q.repeated_batches) notes.push("相同工具参数连续出现 " + number(q.repeated_batches) + " 轮");
      if (q.pressure_trim) notes.push("内存退让");
      if (q.reserve_trim) notes.push("预留空间不足，回收缓存");
      if (q.reserve_lost) notes.push("预留空间不足，生成中断");
      if (q.retained_input) notes.push("中断后保留输入 " + number(q.retained_input));
      if (q.fork_prefix) notes.push("保留主任务");
      if (q.compacted) notes.push("摘录 −" + number(q.saved_tokens));
      if (q.indexed_excerpts && !q.compacted) notes.push("沿用摘录 " + number(q.indexed_excerpts));
      if (q.disk_cut_restored) notes.push("恢复摘录边界");
      if (q.recalled_lines) notes.push("追问补回 " + number(q.recalled_lines) + " 处");
      if (q.warmed_lines) notes.push("提前保留 " + number(q.warmed_lines) + " 行");
      if (q.warm_deferred) notes.push("未预留源码行");
      if (q.recall_deferred) notes.push("补回源码将超预算");
      if (q.cut_deferred) notes.push("暂缓摘录");
      if (q.trim_saved) notes.push("旧摘录再省 " + number(q.trim_saved));
      if (q.hot_hit) notes.push("热命中");
      if (q.disk_hits) notes.push("SSD");
      if (q.disk_base) notes.push("增量写入");
      if (q.reclaimed_mib) notes.push("回收 " + MiB(q.reclaimed_mib));
      const newTokens = known ? q.input - (q.reused || 0) : null;
      const text = label(id) + "，输入 " + number(q.input) + "，复用 " + number(q.reused) +
        "，新计算 " + number(newTokens) + "，余量 " + number(q.headroom) + "。" + notes.join(" ");
      return '<button class="mem-flow" data-focus="' + id + '" aria-label="' + safe(text) + '" title="' + safe(text) + '">' +
        '<b>' + label(id) + "</b>" + meter(ctx,[q.reused, newTokens, q.requested_output]) +
        '<span class="mem-n">' + number(q.input) + '</span><span class="mem-note">' +
        (notes.join(" · ") || (known ? "新算 " + number(newTokens) : stages[q.phase] || "—")) + "</span></button>";
    }).join("");
    html("flows", markup || '<div class="empty">等待第一条请求</div>');
  }
  function profile() {
    const { model: m, policy: p, calibration: c } = data.info;
    const bytes = data.info.budget?.layouts?.find(v => v.bits === (p.kv_bits || 16))?.bytes_per_token;
    const summary = [
      ["会话总窗口", number(p.context) + " token"],
      ["单轮最大输出", number(p.output) + " token"],
      ["预填充分块上限", number(p.prefill)],
      ...(p.aligned_prefill ? [["前缀复用边界", "整块或原长重试"]] : []),
      [bytes ? "当前精度每个位置的 KV" : "原生精度每个位置的 KV", fmt((bytes || m.kv_bytes) / 1024, " KiB", 1)],
      ["本地磁盘缓存", data.info.ssd_mib ? number(data.info.ssd_mib) + " MiB" : "关闭"],
      ["闲置分支预算", p.hot_mib ? number(p.hot_mib) + " MiB" : "关闭"],
      ["缓存闲置回收", data.info.cache_idle ? fmt(data.info.cache_idle, " s", 0) : "关闭"],
      ["闲置卸载权重", data.info.standby_after ? fmt(data.info.standby_after, " s", 0) : "关闭"],
      ["首次加载权重", data.info.start_standby ? "首次生成时" : "启动时"],
      ...(data.info.reserve_mib ? [
        ["为其他程序预留", MiB(data.info.reserve_mib)],
        ["已加载时暂缓生成", number(data.info.room_refusals || 0) + " 次"],
        ["生成中让出预留内存", number(data.info.reserve_interruptions || 0) + " 次"],
      ] : []),
      ...(data.info.wake_refusals ? [["内存不足暂缓唤醒", number(data.info.wake_refusals) + " 次"]] : []),
      ...(data.info.deferred_loads ? [["加载中退回待机", number(data.info.deferred_loads) + " 次"]] : []),
      ...(data.info.max_identical_rounds ? [
        ["相同工具往返上限", "连续 " + number(data.info.max_identical_rounds) + " 轮"],
        ["重复往返拦截", number(data.info.repeat_refusals || 0) + " 次"],
      ] : []),
      ...(data.info.max_failed_rounds ? [
        ["工具全部报错上限", "连续 " + number(data.info.max_failed_rounds) + " 轮"],
        ["连续报错拦截", number(data.info.failed_refusals || 0) + " 次"],
      ] : []),
      ["断开后保留已计算的文本输入", p.resume_input ? "已启用" : "关闭"],
      ["旧工具结果摘录", p.compact_tools ? "启用 · 有损" : "关闭"],
      ...(p.keep_symbols ? [["优先保留首轮点名的代码片段", "每条摘录至多两处"]] : []),
      ...(p.follow_lines ? [["追问历史行号", "本次至多补回两处"]] : []),
      ...(p.warm_lines ? [["提前保留源码行", "小文件 · 最多两处"]] : []),
      ...(p.trim_excerpts ? [["二次缩短旧摘录", "普通摘录仍超预算时尝试"]] : []),
      ["默认思考档位", data.info.mode],
    ];
    const startup = data.info.startup;
    if (data.info.loading) {
      const { done, layers } = data.info.loading;
      summary.push(["已加载解码层", number(done) + " / " + number(layers)]);
    } else if (startup) {
      summary.push(
        ["模型加载", fmt(startup.load_s, " s", 2)],
        ["内部预热", fmt(startup.warmup_s, " s", 2)],
        ["加载至可接单", fmt(startup.ready_s, " s", 2)],
      );
    }
    const width = decodeName;
    const model = [
      ["模型架构", m.family],
      ["视觉输入", m.vision ? "支持" : "关闭"],
      ["草稿头", m.draft ? (m.draft_kind === "dflash" ? "DFlash 2" : "MTP") : "未加载"],
      ...(m.vision ? [["末尾改写缓存", p.cache_edits ? "已启用" : "关闭"]] : []),
      ...(p.lookup ? [["复制验证上限", number(p.lookup) + " token · 仅文本"]] : []),
      ...(p.tiled_verify ? [["草稿验证", "分块读取权重 · 按需回退循环状态"]] : []),
      ["短上下文", width(p.block)],
      ["≥ " + number(p.threshold) + " 位置", p.context > p.threshold ? width(p.long_block) : "超出当前窗口"],
    ];
    html(
      "config",
      `<article><h2>当前预算</h2>${kv(summary)}</article><article><h2>解码策略</h2>${kv(model)}</article>`,
    );
    if (!c) {
      html(
        "profiles",
        `<h2>当前使用启动配置</h2><p class="note">没有应用本机调优结果。停止服务后，可用两类合成输入做配对计时。</p><p class="note"><code>./atelier tune ${safe(m.alias)}</code></p>`,
      );
      return;
    }
    let s = `<h2>${c.axis === "block" ? "验证块" : "预填充分块"} · 采用 ${number(c.pick)}</h2>
 <p class="note">按冷前缀下的整次生成用时计算。每种输入都不能慢于基线，两种输入速度比的几何均值至少 1.05，且输出词元一致。仅为本机短输入标定。</p>
 <div class="scroll"><table><thead><tr><th>候选</th><th>表格用时</th><th>代码用时</th><th>相对速度</th><th>输出与压力</th><th>决定</th></tr></thead><tbody>`;
    for (const v of c.report) {
      s += `<tr><td>${number(v.option)} ${v.option === c.baseline ? "· 基线" : ""}</td>${v.metrics.map((i) => "<td>" + fmt(i.seconds, " s", 3) + "</td>").join("")}<td>${fmt(v.relative, "×", 3)}</td><td>${v.stable ? "通过" : "未通过"}</td><td>${v.option === c.pick ? "已采用" : v.passed ? "备选" : "未达标"}</td></tr>`;
    }
    html("profiles", s + "</tbody></table></div>");
  }
  function focusRow() {
    const rows = runningRows();
    const r = rows.find((r) => r.id === selected) || rows.at(-1);
    if (!r) selected = null;
    $("phase").textContent = r ? phaseLabel(r) : "等待中";
    $("phase").className = "tag" + (r && (r.status >= 400 || r.output_limit) ? " warn" : "");
    $("currentTitle").textContent = r
      ? (selected ? "查看" : data.current ? "当前" : "最近") + "请求 " + label(r.id)
      : "请求明细";
    $("latest").hidden = selected == null;
    if (!r) {
      html("detail", '<div class="empty">发起一次本地请求后，这里会显示分段用时。</div>');
      return;
    }
    const ratio = r.ttft_s && r.seconds ? Math.min(100, (r.ttft_s / r.seconds) * 100) : 0;
    const speed =
      r.phase === "prefill"
        ? number(r.prefill_done) + " / " + number(r.input - r.reused)
        : fmt(r.decode_tps, " tok/s", 1);
    const stats = [
      ...(data.info.study && scenarios[r.scenario] ? [["实验步骤", scenarios[r.scenario] + (r.handoff ? " · 交接后" : "")]] : []),
      ...(data.info.study?.native ? [
        ["客户端", r.restart ? "Claude Code · 新会话" : "Claude Code"],
        ["工单号 · 输入 / 输出", (r.has_ticket ? "有" : "无") + " / " + (r.output_ticket ? "有" : "无")],
        ["调用 · Read / Edit", number(r.read_calls) + " / " + number(r.edit_calls)],
      ] : []),
      ["输入 · 复用", number(r.input) + " · " + percent(pct(r)).replace("&lt;", "<")],
      ["复用 · 需计算", number(r.reused) + " · " + number(r.input - r.reused) + " token"],
      ["输出 · " + (r.phase === "prefill" ? "预填充进度" : "解码"), number(r.output) + " · " + speed],
      data.info.study?.native ? ["缓存合计 · 预填充分块", MiB(r.cache_mib) + " · " + number(r.step)] :
        ["缓存 · 分块", (nameOf[r.cache] || "—") + " · " + number(r.step)],
      [
        "验证块 · 草稿采纳",
        decodeName(r.block) +
          " · " +
          fmt(r.proposed ? (100 * r.accepted) / r.proposed : null, "%", 1),
      ],
      [
        "图片命中 · 工具调用",
        number(r.image_hits || 0) + "/" + number(r.images || 0) + " · " + number(r.calls || 0),
      ],
    ];
    if (r.lookup_rounds) stats.push(["复制采纳 · 提议", number(r.lookup_accepted) + " / " + number(r.lookup_proposed) + " · " + number(r.lookup_rounds) + " 轮"]);
    if (data.info.ssd_mib)
      stats.push(
        ["磁盘恢复 · 写入", number(r.disk_hits || 0) + " token · " + number(r.disk_saved || 0, 1) + " MiB"],
        ["磁盘用时 · 异常", fmt(r.disk_s, " s", 3) + " · " + number(r.disk_errors || 0)],
      );
    if (selected) {
      if (Number.isFinite(r.headroom)) stats.push(["输出预算 · 空余位置", number(r.requested_output) + " · " + number(r.headroom)]);
      if (Number.isFinite(r.kv_mib) || Number.isFinite(r.recurrent_mib)) stats.push(["注意力 KV · 循环状态", MiB(r.kv_mib) + " · " + MiB(r.recurrent_mib)]);
      if (r.tool_anchor) stats.push(["工具快照目标", number(r.tool_anchor)]);
      if (r.trim_anchor) stats.push(["旧摘录快照目标", number(r.trim_anchor)]);
      if (r.disk_trim_saved) stats.push(["SSD 旧摘录前缀写入", number(r.disk_trim_saved)]);
      if (r.root_anchor) stats.push([r.pinned_root ? "共享前缀已固定" : "共享快照目标", number(r.root_anchor)]);
      if (r.hot_hit) stats.push(["命中来源", "闲置分支"]);
      if (r.retained_input) stats.push(["断开后保留的输入", number(r.retained_input) + " token"]);
      if (r.disk_parts) stats.push(["SSD 读取片段", number(r.disk_parts - (r.disk_skipped_parts || 0)) + " / " + number(r.disk_parts)]);
      if (r.disk_live) stats.push(["沿用内存 KV · 免读快照", number(r.disk_live) + " token · " + fmt(r.disk_avoided_mib, " MiB", 1)]);
      if (r.disk_delta) stats.push(["SSD 比内存多复用", number(r.disk_delta) + " token"]);
      if (r.disk_skips) stats.push(["内存保护跳过恢复", number(r.disk_skips) + " 次"]);
      if (r.disk_root_saved) stats.push(["SSD 共享前缀写入", number(r.disk_root_saved)]);
      if (r.disk_root_hit) stats.push(["SSD 共享前缀恢复", number(r.disk_root_hit)]);
      if (r.disk_tool_hit) stats.push(["SSD 工具分叉恢复", number(r.disk_tool_hit)]);
      if (r.aligned_replay != null) stats.push(["分块对齐重算", number(r.aligned_replay) + " token"]);
      if (r.disk_rows) stats.push(["SSD 末段 KV 行 · 继承位置", number(r.disk_rows) + " · " + number(r.disk_base)]);
      if (r.fork_prefix) stats.push(["分支共享位置", number(r.fork_prefix) + " token"]);
      if (r.pressure_trim) stats.push(["请求中内存退让", r.pressure_step ? "后续分块上限 " + number(r.pressure_step) : "已释放可回收缓存"]);
      if (r.prefill_checks) stats.push(["预填充层间检查", number(r.prefill_checks) + " 次"]);
      if (r.prefill_interval_s) stats.push(["预填充最长连续计算", fmt(r.prefill_interval_s, " s", 3)]);
      if (r.reserve_trim) stats.push(["预留不足时回收缓存", MiB(r.reserve_freed_mib || 0)]);
      if (r.reserve_lost) stats.push(["生成中断", "预留内存不足，已放弃本次缓存"]);
      if (r.parked_prefix) stats.push(["缩存位置 · 释放", number(r.parked_prefix) + " · " + fmt(r.park_saved_mib, " MiB", 1)]);
      if (r.idle_trim_mib) stats.push(["分支间腾出空间", fmt(r.idle_trim_mib, " MiB", 1)]);
      if (r.tokenizer_reused) stats.push(["CPU 跳过分词", number(r.tokenizer_reused) + " token"]);
      if (r.tokenizer_parked) stats.push(["其中来自停放分支", number(r.tokenizer_parked) + " token"]);
      if (r.tokenizer_local) stats.push(["同次试算复用分词", number(r.tokenizer_local) + " token"]);
      if (r.grouped_calls) stats.push(["共享读取 · 各层调用", number(r.grouped_calls)]);
      if (r.tiled_calls) stats.push(["分块投影 · 各层调用", number(r.tiled_calls)]);
      if (r.gdn_blocks) stats.push(["GDN 部分回退 · 各层合计", number(r.gdn_replays || 0) + " / " + number(r.gdn_blocks)]);
      if (r.stop_trim) stats.push(["停止符后丢弃的草稿位置", number(r.stop_trim)]);
      if (r.park_anchor) stats.push(["切换时可保留边界", number(r.park_anchor) + " token"]);
      if (r.visual_mib) stats.push(["图像特征及网格", fmt(r.visual_mib, " MiB", 2)]);
      if (r.excerpts) stats.push(["摘录条数 · 本次新省", number(r.excerpts) + " · " + number(r.saved_tokens || 0) + " token"]);
      if (r.trimmed_excerpts) stats.push(["其中二次缩短", number(r.trimmed_excerpts) + " 条在用 · 本次节省 " + number(r.trim_saved || 0) + " token"]);
      if (r.symbol_lines) stats.push(["摘录匹配代码标识符", number(r.symbol_lines) + " 处"]);
      if (r.source_lines) stats.push(["摘录匹配文件行号", number(r.source_lines) + " 处"]);
      if (r.warmed_lines) stats.push(["提前保留源码行", number(r.warmed_lines) + " 处 · 增加 " + number(r.warm_tokens) + " token"]);
      if (r.warm_deferred) stats.push(["提前保留源码行", "优先保留回答空间"]);
      if (r.recalled_lines) {
        stats.push(["追问补回历史源码", number(r.recalled_lines) + " 处 · 增加 " + number(r.recall_tokens) + " token"]);
        stats.push(["相对原摘录变化的后缀", number(r.recall_suffix) + " token"]);
      }
      if (r.recall_deferred) stats.push(["追问补回历史源码", "保留输出预算，沿用原摘录"]);
      if (r.indexed_excerpts) stats.push(["沿用摘录位置", number(r.indexed_excerpts) + " 条 · 跳过重新筛选"]);
      if (r.disk_cut_saved || r.disk_cut_restored) stats.push(["SSD 摘录边界", [r.disk_cut_restored && "已核验并恢复", r.disk_cut_saved && "已保存"].filter(Boolean).join(" · ")]);
      if (r.cut_suffix != null) stats.push(["新摘录前后 · 相同开头 / 变化后缀", number(r.cut_prefix) + " / " + number(r.cut_suffix) + " token"]);
      if (r.cut_deferred) stats.push(["本次保留前缀", "窗口仍够用，暂缓摘录"]);
      if (r.context_full) stats.push(["窗口不足", "请先压缩历史或减小输出预算"]);
      if (r.request_floor_mib) stats.push(["本次准入所需余量", MiB(r.request_floor_mib)]);
      if (r.credited_mib) stats.push(["已验证前缀抵扣", MiB(r.credited_mib)]);
      if (r.memory_refused) stats.push(["暂缓生成", "内存不足或状态未知，已保留原会话"]);
      if (r.output_limit) stats.push(["到达输出上限", "检查单轮上限和剩余窗口"]);
      if (r.tool_rejected) stats.push(["未解析工具批次", "未向客户端发出操作"]);
      if (r.tool_results) {
        stats.push(["本次输入中的工具回执", number(r.tool_results) + " 条"]);
        if (r.tool_errors != null) stats.push(["其中客户端标记失败", number(r.tool_errors) + " 条 · 含历史"]);
      }
      if (r.repeated_batches) stats.push(["末尾相同工具参数", number(r.repeated_batches) + " 轮"]);
      if (r.identical_rounds) stats.push(["其中回复和回执也相同", number(r.identical_rounds) + " 轮"]);
      if (r.failed_rounds) stats.push(["末尾工具全部报错", number(r.failed_rounds) + " 轮"]);
      if (Number.isFinite(r.common) && Number.isFinite(r.reused)) {
        stats.push(["公共前缀 · 重算", number(r.common) + " · " + number(r.common - r.reused) + " token"]);
      }
      stats.push(
        ["请求路径", r.route],
        ["首段可见文字", fmt(r.visible_s)],
        ["排队时间（含唤醒）", fmt(r.wait_s)],
        ...(Number.isFinite(r.wait_s) && Number.isFinite(r.ttft_s) ? [["入队到首 token", fmt(r.wait_s + r.ttft_s, " s", 2)]] : []),
        ["思考档位", r.mode],
        ["状态码", r.status || "—"],
      );
    }
    html(
      "detail",
      `<div class="amount">${number(r.seconds, 2)}<span class="unit">s</span></div>
 <div class="bar"><i style="width:${ratio}%"></i><i style="width:${r.ttft_s ? 100 - ratio : 0}%"></i></div>
 <div class="barLegend"><span><i class="dot" style="color:var(--lime)"></i>首 token ${fmt(r.ttft_s)}</span><span><i class="dot" style="color:var(--green)"></i>解码 ${fmt(r.decode_s ?? (r.ttft_s ? r.seconds - r.ttft_s : null))}</span></div>` +
        kv(stats),
    );
  }
  function table(id, source) {
    if (!source.length) {
      html(id, '<div class="empty">暂无符合条件的请求</div>');
      return;
    }
    let s =
      '<div class="scroll"><table><thead><tr><th>请求</th><th>类型</th><th>输入</th><th>复用率</th><th>引擎首字</th><th>输出</th><th>解码 tok/s</th><th>引擎用时</th><th>状态</th></tr></thead><tbody>';
    for (const r of source.slice().reverse()) {
      const kind = scenarios[r.scenario] || (r.images ? "图文" : r.calls || r.tool_results ? "工具" : "文本");
      s += `<tr data-id="${Number(r.id)}" class="${r.id === selected ? "view" : ""}"><td><button>${label(Number(r.id))}</button><time>${local(r.at)}</time></td>
   <td>${kind}</td><td>${number(r.input)}</td><td>${percent(pct(r))}</td><td>${fmt(r.ttft_s)}</td><td>${number(r.output)}</td><td>${number(r.decode_tps, 1)}</td><td>${fmt(r.seconds)}</td>
   <td class="status ${r.status >= 400 || r.output_limit ? "bad" : ""}"><i class="dot"></i>${phaseLabel(r)}</td></tr>`;
    }
    html(id, s + "</tbody></table></div>");
  }
  function history() {
    const filter = {
      all: () => true,
      tool: (r) => r.calls || r.tool_results,
      image: (r) => r.images,
      rewind: (r) => r.cache === "rewind",
      compact: (r) => r.compacted,
      hot: (r) => r.hot_hit,
      failed: (r) => r.status >= 400,
    };
    const rows = runningRows().filter(filter[$("filter").value]);
    $("nRows").textContent = number(rows.length) + " / " + number(data.total);
    table("table", rows);
  }
  const value = (r, key) => {
    if (key === "reuse") return pct(r);
    if (key === "peak_mib") return r.peak_mib == null ? null : r.peak_mib / 1024;
    if (key === "new_input") return newInput(r);
    return r[key];
  };
  let mapped = [];
  function plot() {
    if (!data || page !== "overview") return;
    const host = $("chart"),
      svg = host.querySelector("svg"),
      w = host.clientWidth,
      h = host.clientHeight;
    const [title, unit, d] = axes[signal],
      all = runningRows().slice(-40);
    const queued = signal === "ttft_s" && hasWait(all);
    const fresh = signal === "new_input";
    const read = (r) => queued ? firstToken(r, true) : value(r, signal);
    const caption = signal !== "ttft_s" ? title : queued ? "首字含排队" : "引擎首字";
    $("scale").textContent = caption + " · " + unit;
    $("chartNote").textContent = fresh ? "虚线为总输入" : queued ? "虚线为引擎耗时" : "最近 " + all.length + " 次请求";
    const left = fresh ? 53 : 39,
      right = w - 15,
      top = 14,
      bottom = h - 27;
    const vals = all.map(read).filter(Number.isFinite);
    if (fresh) for (const r of all) if (Number.isFinite(read(r))) vals.push(r.input);
    $("empty").textContent = fresh ? "等待有复用记录的成功请求" : "等待第一条请求";
    $("empty").hidden = !!vals.length;
    $("tip").hidden = true;
    if (!vals.length || right <= left) {
      mapped = [];
      svg.innerHTML = "";
      return;
    }
    const raw = Math.max(...vals, 0.1) / 4,
      exp = 10 ** Math.floor(Math.log10(raw));
    const tick = fresh ? Math.max(1, exp / 2) : exp / 2;
    const span = signal === "reuse" ? 100 : Math.ceil(raw / tick) * tick * 4;
    const y = (v) => top + (1 - v / span) * (bottom - top);
    const x = (i) => (all.length === 1 ? (left + right) / 2 : left + (i * (right - left)) / (all.length - 1));
    let out = `<defs><linearGradient id="wash" x1="0%" x2="0%" y1="0%" y2="100%"><stop offset="0%" stop-color="var(--green)" stop-opacity=".17"/><stop offset="100%" stop-color="var(--green)" stop-opacity=".008"/></linearGradient></defs>`;
    for (let i = 0; i <= 4; i++) {
      let v = (i * span) / 4,
        t = y(v);
      out += `<path d="M${left},${t} H${right}" fill="none" stroke="var(--line)" stroke-dasharray="${i ? "3 4" : "0"}"/><text x="${left - 9}" y="${t + 4}" text-anchor="end">${Number(v.toPrecision(3))}</text>`;
    }
    const tickCount = Math.min(all.length, w < 520 ? 4 : 7);
    for (let k = 0; k < tickCount; k++) {
      const i = tickCount === 1 ? 0 : Math.round((k * (all.length - 1)) / (tickCount - 1));
      out += `<text x="${x(i)}" y="${h - 5}" text-anchor="middle">${label(Number(all[i].id))}</text>`;
    }
    mapped = all.map((r, i) => ({ x: x(i), y: y(read(r)), r, v: read(r) }));
    let series = [];
    function finish() {
      if (!series.length) return;
      const path = "M" + series.map((p) => p.x + "," + p.y).join(" L");
      out += `<path d="${path} V${bottom} H${series[0].x} Z" fill="url(#wash)"/><path d="${path}" fill="none" stroke="var(--green)" stroke-width="2.25" stroke-linejoin="round"/>`;
      series = [];
    }
    for (const pt of mapped) {
      if (!Number.isFinite(pt.v)) finish();
      else series.push(pt);
    }
    finish();
    if (queued || fresh) {
      let path = "", cmd = "M";
      for (const pt of mapped) {
        if (!Number.isFinite(pt.v)) {
          cmd = "M";
          continue;
        }
        const t = y(fresh ? pt.r.input : pt.r.ttft_s);
        path += `${cmd}${pt.x},${t}`;
        cmd = "L";
        if (Math.abs(t - pt.y) > 4) {
          out += `<circle cx="${pt.x}" cy="${t}" r="2" fill="var(--mid)"/>`;
        }
      }
      out += `<path data-series="${fresh ? "input" : "engine"}" d="${path}" fill="none" stroke="var(--mid)" stroke-width="1.5" stroke-dasharray="4 4"/>`;
    }
    const markers = data.info.study?.native;
    if (markers && all.some(r => r.restart || r.scenario === "summary")) {
      $("chartNote").textContent = (fresh ? "虚线为总输入 · " : "") + "竖线为摘要或新会话";
    }
    if (fresh || markers) {
      for (const pt of mapped) {
        const name = markers ? (pt.r.restart ? "新会话" : pt.r.scenario === "summary" ? "摘要" : "") :
          (pt.r.handoff ? "交接" : pt.r.compacted ? "摘录" : "");
        if (!Number.isFinite(pt.v) || !name) continue;
        out += `<path data-change="${name}" d="M${pt.x},${top} V${bottom}" stroke="var(--mid)" opacity=".5" stroke-dasharray="2 3"/>`;
      }
    }
    const chosen = hover ?? selected ?? all.at(-1).id;
    for (const pt of mapped) {
      if (!Number.isFinite(pt.v)) continue;
      const highlight = pt.r.id === chosen;
      if (highlight) {
        out += `<path d="M${pt.x},${top} V${bottom}" stroke="var(--green)" opacity=".35" stroke-dasharray="3 3"/><circle cx="${pt.x}" cy="${pt.y}" r="9" fill="var(--green)" opacity=".14"/>`;
        if (hover != null) {
          const tip = $("tip");
          const when = local(pt.r.at);
          tip.innerHTML = label(Number(pt.r.id)) + (when ? " · " + when : "");
          if (fresh && pt.r.compacted) tip.innerHTML += " · 摘录";
          if (fresh && pt.r.handoff) tip.innerHTML += " · 交接";
          if (markers) tip.innerHTML += (pt.r.restart ? " · 新会话" : "") + " · " + safe(scenarios[pt.r.scenario]);
          tip.innerHTML += `<br><b>${fmt(pt.v, " " + unit, d)}</b>`;
          if (queued) tip.innerHTML += ` · 引擎 ${fmt(pt.r.ttft_s)}`;
          if (fresh) tip.innerHTML += `<br>总输入 ${number(pt.r.input)}`;
          tip.hidden = false;
          tip.style.left = Math.max(0, Math.min(w - tip.offsetWidth, pt.x - tip.offsetWidth / 2)) + "px";
          const above = pt.y - tip.offsetHeight - 13;
          tip.style.top = (above > 0 ? above : pt.y + 13) + "px";
        }
      }
      out += `<circle cx="${pt.x}" cy="${pt.y}" r="${highlight ? 4 : 2.35}" fill="var(--green)" stroke="var(--sheet)" stroke-width="1"/>`;
    }
    svg.innerHTML = out;
    host.setAttribute("aria-label", caption + "。方向键查看每次请求，回车选择。");
  }
  function status(message, tone) {
    const el = $("badge");
    el.className = tone;
    el.lastElementChild.textContent = message;
  }
  function render() {
    if (!data) return;
    const { model: m, hardware: h } = data.info;
    const live = !snap;
    const phases = {
      starting: "加载权重",
      warming: "预热中",
      unloading: "释放权重中",
      standby: "待机 · 按需加载",
      headroom: "待机 · 仅计数",
      reloading: "重新加载权重",
      ready: "在线",
      busy: "队列已满",
      pressure: "等待内存恢复",
      stopping: "卸载中",
      stopped: "已停止",
    };
    if (data.info.loading) {
      const { done, layers } = data.info.loading;
      phases.starting = phases.reloading = "载入 " + number(done) + "/" + number(layers) + " 层";
    }
    const mode =
      data.state === "demo"
        ? "模拟数据"
        : snap
          ? "离线回放"
          : paused
            ? "暂停刷新"
            : phases[data.state] || "载入中";
    const blocked = live && !paused && ["pressure", "busy", "headroom"].includes(data.state);
    status(mode, blocked || data.state === "demo" ? "warn" : snap || paused ? "grey" : "");
    $("model").textContent = m.alias;
    $("bits").textContent = m.bits + "-bit";
    $("identity").textContent =
      (m.vision ? "MLX-VLM" : "MLX-LM") + "   /   " + (m.vision ? "VISION + TEXT" : "TEXT");
    $("device").textContent =
      h.chip +
      " · " +
      h.memory_gib +
      " GiB · " +
      number(data.info.policy.context) +
      " 上下文 · " +
      (data.info.policy.block > 1 ? decodeName(data.info.policy.block) : "单步解码");
    $("fresh").textContent =
      data.state === "demo"
        ? "示例会话 · 非实测"
        : live
          ? paused
            ? "已暂停"
            : "同步于 " + local(Date.now() / 1000)
          : data.info.study
            ? "本机实测 · 每个条件各跑一次"
            : Number.isFinite(data.info.since)
              ? new Date(data.info.since * 1000).toLocaleString("zh-CN")
              : "已移除时间戳";
    $("sid").textContent = data.info.id;
    $("freeze").hidden = !live;
    $("freeze").textContent = paused ? "继续刷新" : "暂停刷新";
    const warnings = [];
    if (data.write_error) warnings.push("无法保存本地计数");
    if (data.system.timing_unstable)
      warnings.push("基准期间内存压力升高、发生换出或读数不全，保留用时，不报告加速比");
    else if (data.info.memory_stop === "swap") warnings.push("8 秒内整机换出达到 512 MiB，触发保护卸载");
    else if (data.system.swap_recent_mib >= 128) warnings.push("近期整机换出较多，暂缓接收新请求");
    else if (data.system.pressure >= 2) warnings.push("整机内存压力升高，暂缓接收新请求");
    else if (data.state === "pressure") warnings.push("内存压力读数不可用，暂缓接收新请求");
    else if (data.state === "headroom") warnings.push("可回收内存低于唤醒下限。仍可在 CPU 上预检上下文");
    if (data.total > data.rows.length + (data.current ? 1 : 0))
      warnings.push("已滚动保留最近 " + data.rows.length + " 条，请求统计仅限此窗口");
    if (!data.record && live) warnings.push("仅本次进程可见，未写入磁盘");
    $("warning").hidden = !warnings.length;
    $("warning").textContent = warnings.join(" · ");
    if (page === "overview") {
      digest();
      comparison();
      focusRow();
      table("recent", data.rows.slice(-5));
      plot();
    } else if (page === "memory") memoryView();
    else if (page === "history") history();
    else profile();
  }
  function screen(name) {
    page = name;
    document.querySelectorAll("[data-screen]").forEach((b) => {
      const active = b.dataset.screen === name;
      $(b.dataset.screen).hidden = !active;
      if (active) b.setAttribute("aria-current", "page");
      else b.removeAttribute("aria-current");
    });
    hover = null;
    render();
  }
  function selectRow(id) {
    selected = id;
    screen("overview");
    window.scrollTo({ top: 0, behavior: "instant" });
  }
  document.addEventListener("click", (e) => {
    const btn = e.target.closest("button"),
      tr = e.target.closest("tr[data-id]");
    if (tr) selectRow(Number(tr.dataset.id));
    if (!btn) return;
    if (btn.dataset.focus) selectRow(Number(btn.dataset.focus));
    if (btn.dataset.screen) screen(btn.dataset.screen);
    if (btn.dataset.metric) {
      signal = btn.dataset.metric;
      document
        .querySelectorAll("[data-metric]")
        .forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      plot();
    }
    if (btn.id === "theme") {
      root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
      plot();
    }
    if (btn.id === "latest") selectRow(null);
    if (btn.id === "all") {
      screen("history");
      window.scrollTo(0, 0);
    }
    if (btn.id === "freeze") {
      paused = !paused;
      render();
      if (!paused) refresh();
    }
  });
  $("filter").onchange = history;
  const host = $("chart");
  function nearest(e) {
    const near = e.clientX - host.getBoundingClientRect().left;
    return mapped.reduce((p, q) => (Math.abs(q.x - near) < Math.abs(p.x - near) ? q : p)).r.id;
  }
  host.addEventListener("pointermove", (e) => {
    if (mapped.length) {
      hover = nearest(e);
      plot();
    }
  });
  host.addEventListener("pointerleave", () => {
    hover = null;
    plot();
  });
  host.addEventListener("click", (e) => {
    if (mapped.length) selectRow(nearest(e));
  });
  host.addEventListener("keydown", (e) => {
    if (!mapped.length) return;
    if (e.key === "Enter" && hover != null) {
      selectRow(hover);
      return;
    }
    if (!["ArrowLeft", "ArrowRight", "Escape"].includes(e.key)) return;
    e.preventDefault();
    const at = mapped.findIndex((p) => p.r.id === (hover ?? selected ?? mapped.at(-1).r.id));
    hover =
      e.key === "Escape"
        ? null
        : mapped[Math.min(mapped.length - 1, Math.max(0, at + (e.key === "ArrowLeft" ? -1 : 1)))].r.id;
    plot();
  });
  new ResizeObserver(() => plot()).observe(host);
  async function refresh() {
    if (paused || requesting) return;
    requesting = true;
    try {
      const res = await fetch("/api/status", {
        headers: { "X-Atelier": "board" },
        cache: "no-store",
        signal: AbortSignal.timeout(4000),
      });
      if (!res.ok) throw new Error();
      const next = await res.json();
      if (!paused) {
        if (data && data.info.id !== next.info.id) {
          selected = null;
          hover = null;
        }
        data = next;
        render();
      }
    } catch {
      status("已断开", "warn");
      $("fresh").textContent = "保留上次快照 · 等待重连";
    } finally {
      requesting = false;
    }
  }
  // Only the offline replay can supply comparisons. Preserve the chosen tab
  // but reset per-run request IDs, filters and the most informative metric.
  if (snap && data.info.study && Array.isArray(data.alternatives)) {
    const trials = [data, ...data.alternatives];
    const runs = $("runs");
    runs.classList.toggle("native", Boolean(data.info.study.native));
    $("study").hidden = false;
    function switchRun(i) {
      data = trials[i];
      const trial = data.info.study;
      $("finding").textContent = trial.note;
      Array.from(runs.children).forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
      $("filter").selectedIndex = 0;
      selected = trial.focus;
      hover = null;
      signal = trial.metric;
      document.querySelectorAll("[data-metric]").forEach((b) =>
        b.setAttribute("aria-pressed", String(b.dataset.metric === signal)));
      render();
    }
    trials.forEach((trial, i) => {
      const button = document.createElement("button");
      button.textContent = trial.info.study.label;
      button.addEventListener("click", () => switchRun(i));
      runs.append(button);
    });
    switchRun(0);
  }
  if (location.hash === "#memory") screen("memory");
  if (snap) render();
  else {
    refresh();
    setInterval(refresh, 1200);
  }
})();
