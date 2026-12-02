/* Latest-only rendering and a single wall-clock-driven FK request loop. */
(function () {
    "use strict";
    const renderers = new Map();
    const graphIds = ["fk-plot", "ik-plot", "intermediate-plot", "workspace-plot"];
    const wheelIdleMs = 160;
    const interactionFrameMs = 100;
    const motion = {initialized: false, playing: false, busy: false, revision: 0,
        sequence: 0, timer: null, clicks: 0, expected: null, pose: null};
    const noUpdate = () => window.dash_clientside.no_update;
    const set = (id, props) => window.dash_clientside.set_props(id, props);

    function rendererState(id) {
        if (!renderers.has(id)) renderers.set(id, {
            pending: null, running: false, last: null, graph: null, camera: null,
            pointers: new Set(), wheelTimer: null, cameraListener: null,
            wakeTimer: null, lastDraw: -Infinity
        });
        return renderers.get(id);
    }
    const interacting = state => state.pointers.size > 0 || state.wheelTimer !== null;
    const copyCamera = camera => camera ? JSON.parse(JSON.stringify(camera)) : null;

    function bindGraph(id, state, graph) {
        if (state.graph !== graph) {
            if (state.graph && state.cameraListener && state.graph.removeListener) {
                state.graph.removeListener("plotly_relayout", state.cameraListener);
                state.graph.removeListener("plotly_relayouting", state.cameraListener);
            }
            state.graph = graph;
            state.cameraListener = null;
            state.camera = copyCamera(graph.layout && graph.layout.scene && graph.layout.scene.camera);
            state.pointers.clear();
            clearTimeout(state.wheelTimer);
            state.wheelTimer = null;
            clearTimeout(state.wakeTimer);
            state.wakeTimer = null;
        }
        if (!state.cameraListener && graph.on) {
            state.cameraListener = event => {
                // Plotly publishes either a complete camera or changed camera fields.
                for (const [key, value] of Object.entries(event || {})) {
                    if (key === "scene.camera") state.camera = copyCamera(value);
                    else if (key.startsWith("scene.camera.")) {
                        const parts = key.slice("scene.camera.".length).split(".");
                        let camera = state.camera || (state.camera = {});
                        for (const part of parts.slice(0, -1)) camera = camera[part] || (camera[part] = {});
                        camera[parts[parts.length - 1]] = typeof value === "object" ? copyCamera(value) : value;
                    }
                }
                // gl3d normally saves its camera only on mouseup. Save public
                // relayouting values now so coordinate restyles cannot rewind it.
                if (state.camera && graph.layout) {
                    graph.layout.scene = Object.assign({}, graph.layout.scene, {camera: copyCamera(state.camera)});
                }
            };
            graph.on("plotly_relayout", state.cameraListener);
            graph.on("plotly_relayouting", state.cameraListener);
        }
    }
    function interactionTarget(event) {
        const graph = event.target && event.target.closest && event.target.closest(".js-plotly-plot");
        if (!graph) return null;
        const id = graphIds.find(name => document.querySelector(`#${name} .js-plotly-plot`) === graph);
        if (!id) return null;
        const state = rendererState(id);
        bindGraph(id, state, graph);
        return {id, state};
    }
    // Delegation covers plots that mount after the asset, including both explorers.
    // Never prevent Plotly's input handling. Coordinate animation keeps running;
    // only scene reconstruction waits for the gesture to finish.
    if (typeof document !== "undefined" && document.addEventListener && window.addEventListener) {
        document.addEventListener("pointerdown", event => {
            const target = interactionTarget(event);
            if (target) target.state.pointers.add(event.pointerId);
        }, true);
        document.addEventListener("wheel", event => {
            const target = interactionTarget(event);
            if (!target) return;
            clearTimeout(target.state.wheelTimer);
            target.state.wheelTimer = setTimeout(() => {
                target.state.wheelTimer = null;
                kick(target.id, target.state);
            }, wheelIdleMs);
        }, {capture: true, passive: true});
        const releasePointer = event => {
            for (const [id, state] of renderers) {
                if (state.pointers.delete(event.pointerId)) kick(id, state);
            }
        };
        window.addEventListener("pointerup", releasePointer, true);
        window.addEventListener("pointercancel", releasePointer, true);
        window.addEventListener("blur", () => {
            for (const [id, state] of renderers) {
                state.pointers.clear();
                clearTimeout(state.wheelTimer);
                state.wheelTimer = null;
                kick(id, state);
            }
        });
    }
    function layoutWithCamera(layout, graph, state) {
        const result = Object.assign({}, layout);
        const camera = state.camera || (graph.layout.scene && graph.layout.scene.camera);
        if (camera) result.scene = Object.assign({}, result.scene, {camera: copyCamera(camera)});
        return result;
    }

    function enqueue(id, data) {
        if (!data) return noUpdate();
        const state = rendererState(id);
        state.last = data;
        // A new marker must not discard an unrendered slice/structure update.
        state.pending = Object.assign({}, state.pending, data);
        kick(id, state);
        return noUpdate();
    }
    function kick(id, state) {
        if (!state.running && state.pending) {
            if (interacting(state)) {
                const data = state.pending;
                const sameStructure = data.traces && !data.empty && state.graph &&
                    state.graph.data && state.graph.data.length === data.traces.length;
                if (!data.marker && (!sameStructure || data.full_figure || data.resize)) return;
                const delay = interactionFrameMs - (performance.now() - state.lastDraw);
                if (delay > 0) {
                    if (state.wakeTimer === null) state.wakeTimer = setTimeout(() => {
                        state.wakeTimer = null;
                        kick(id, state);
                    }, delay);
                    return;
                }
            }
            clearTimeout(state.wakeTimer);
            state.wakeTimer = null;
            state.running = true;
            requestAnimationFrame(() => drain(id, state));
        }
    }
    function markerCoordinates(id, graph) {
        const pose = motion.pose;
        const intermediate = id === "intermediate-plot";
        const q = pose ? (intermediate ? pose.passive_deg : pose.euler_deg) : [null, null, null];
        const ranges = intermediate ? motion.config.intermediate_ranges : motion.config.workspace_ranges;
        const [a, b, c] = q;
        return {indices: [graph.data.length-4, graph.data.length-3, graph.data.length-2, graph.data.length-1],
            x: [pose ? ranges[0] : [null,null], [a,a], [a,a], [a]],
            y: [[b,b], pose ? ranges[1] : [null,null], [b,b], [b]],
            z: [[c,c], [c,c], pose ? ranges[2] : [null,null], [c]]};
    }
    async function drain(id, state) {
        const graph = document.querySelector(`#${id} .js-plotly-plot`);
        if (!graph || !graph.data || !window.Plotly) {
            setTimeout(() => drain(id, state), 50);
            return;
        }
        bindGraph(id, state, graph);
        // A temporarily hidden browser window retains only the newest pose.
        if (graph.offsetParent === null) { state.running = false; return; }
        const data = Object.assign({}, state.pending);
        state.pending = null;
        try {
            if (interacting(state)) {
                // Keep slice rebuilds pending while their existing marker moves.
                const deferred = {};
                for (const key of ["full_figure", "resize"]) {
                    if (data[key]) { deferred[key] = data[key]; delete data[key]; }
                }
                if (data.empty || (data.traces && graph.data.length !== data.traces.length)) {
                    state.pending = Object.assign({}, deferred, data, state.pending);
                    return;
                }
                if (Object.keys(deferred).length) state.pending = Object.assign({}, deferred, state.pending);
            }
            if (data.resize && Plotly.Plots) {
                await Plotly.Plots.resize(graph);
                delete data.resize;
            }
            if (data.full_figure) {
                const figure = data.full_figure;
                const layout = layoutWithCamera(figure.layout, graph, state);
                await Plotly.react(graph, figure.data, layout);
                delete data.full_figure;
            }
            if (state.camera && graph.layout) {
                graph.layout.scene = Object.assign({}, graph.layout.scene, {camera: copyCamera(state.camera)});
            }
            state.lastDraw = performance.now();
            if (id === "intermediate-plot" || id === "workspace-plot") {
                if (motion.config) {
                    const update = markerCoordinates(id, graph);
                    const indices = update.indices;
                    delete update.indices;
                    await Plotly.restyle(graph, update, indices);
                }
            } else if (data.traces || data.empty) {
                const traces = data.empty ? [] : data.traces;
                if (data.empty || graph.data.length !== traces.length) {
                    const layout = layoutWithCamera(Object.assign({}, graph.layout, {annotations: data.empty ? [{
                        text: data.status || "No verified pose", x: 0.5, y: 0.5,
                        xref: "paper", yref: "paper", showarrow: false,
                        font: {color: "#fda4af", size: 15}
                    }] : []}), graph, state);
                    await Plotly.react(graph, traces.map(t => Object.assign({type: "scatter3d"}, t)), layout);
                } else {
                    // The penultimate trace is the fixed drum circles; do not redraw it.
                    const indices = traces.map((_, i) => i).filter(i => traces[i].name !== "Drum rotation circles");
                    await Plotly.restyle(graph, {
                        x: indices.map(i => traces[i].x), y: indices.map(i => traces[i].y),
                        z: indices.map(i => traces[i].z)
                    }, indices);
                }
            }
        } catch (error) { console.error("Kinematics plot update failed", error); }
        finally {
            state.running = false;
            kick(id, state);
        }
    }
    function anglesAt(elapsed, start, config) {
        const phase = 2 * Math.PI * (elapsed - config.ramp) / config.period;
        const loop = config.center.map((c, i) => c + config.amplitudes[i] * Math.sin(phase + config.phases[i]));
        if (elapsed >= config.ramp) return loop;
        const u = Math.max(0, elapsed / config.ramp);
        const blend = u * u * (3 - 2 * u);
        return loop.map((q, i) => start[i] + blend * (q - start[i]));
    }
    function applyPose(data) {
        motion.pose = data.pose;
        set("fk-pose", {data: data.pose});
        set("fk-angle-values", {children: data.angles_text});
        set("fk-status", {children: data.status});
        set("fk-orientation", {children: data.orientation});
        set("fk-matrix", {children: data.matrix});
        set("fk-jacobian", {children: data.jacobian});
        set("fk-inverse-jacobian", {children: data.inverse_jacobian});
        set("fk-jacobian-status", {children: data.jacobian_status});
        set("intermediate-values", {children: data.pose ? data.pose.passive_deg.map((q, i) =>
            `θ${i + 4} = ${q.toFixed(4)}°`).join(" · ") : "No verified FK configuration"});
        if (motion.playing && data.pose) {
            motion.expected = data.pose.angles_deg.slice();
            motion.desired = motion.expected.slice();
            ["theta1", "theta2", "theta3"].forEach((id, i) => set(id, {value: motion.expected[i]}));
        }
        enqueue("fk-plot", data);
        enqueue("intermediate-plot", {marker: true});
        enqueue("workspace-plot", {marker: true});
    }
    function schedule(delay) {
        clearTimeout(motion.timer);
        motion.timer = setTimeout(pump, delay);
    }
    async function pump() {
        clearTimeout(motion.timer);
        motion.timer = null;
        if (motion.busy || !motion.initialized) return;
        motion.busy = true;
        const revision = motion.revision;
        const sequence = ++motion.sequence;
        const started = performance.now();
        const angles = motion.playing ? anglesAt((started - motion.started) / 1000, motion.start, motion.config) : motion.desired;
        const abort = new AbortController();
        const timeout = setTimeout(() => abort.abort(), 8000);
        let failed = false;
        try {
            const response = await fetch("/api/fk", {method: "POST",
                headers: {"Content-Type": "application/json"}, signal: abort.signal,
                body: JSON.stringify({angles, show_frames: motion.showFrames, sequence})});
            if (!response.ok) throw new Error(`FK response ${response.status}`);
            const data = await response.json();
            if (revision === motion.revision && data.sequence === sequence) applyPose(data);
        } catch (error) {
            failed = true;
            if (revision === motion.revision) set("fk-status", {children: "Local FK connection interrupted; retrying…"});
            console.error(error);
        } finally {
            clearTimeout(timeout);
            motion.busy = false;
            if (revision !== motion.revision) schedule(0);
            else if (failed) schedule(1000);
            else if (motion.playing) schedule(Math.max(0, motion.config.interval_ms - (performance.now() - started)));
        }
    }
    function controlFK(a, b, c, clicks, frames, config) {
        const values = [a, b, c].map(Number);
        const showFrames = (frames || []).includes("on");
        const trigger = window.dash_clientside.callback_context.triggered_id;
        motion.config = config;
        if (!motion.initialized) {
            Object.assign(motion, {initialized: true, desired: values, showFrames, clicks: clicks || 0});
            schedule(0);
        } else if (trigger === "fk-animation-button" && clicks !== motion.clicks) {
            motion.clicks = clicks;
            motion.playing = !motion.playing;
            motion.revision++;
            motion.desired = values;
            if (motion.playing) { motion.started = performance.now(); motion.start = values.slice(); }
            set("fk-animation-button", {children: motion.playing ? "Pause FK" : "Animate FK"});
            schedule(0);
        } else if (showFrames !== motion.showFrames) {
            motion.showFrames = showFrames;
            motion.revision++;
            schedule(0);
        } else if (["theta1", "theta2", "theta3"].includes(trigger)) {
            // Programmatic slider echoes belong to the accepted pose, not new input.
            if (motion.expected && values.every((q, i) => Math.abs(q - motion.expected[i]) < 0.0051)) return noUpdate();
            motion.expected = null;
            motion.desired = values;
            motion.playing = false;
            motion.revision++;
            set("fk-animation-button", {children: "Animate FK"});
            schedule(0);
        }
        return noUpdate();
    }
    window.dash_clientside = Object.assign({}, window.dash_clientside, {kinematics: {
        control_fk: controlFK,
        render_fk: data => enqueue("fk-plot", data),
        render_ik: data => enqueue("ik-plot", data),
        render_workspace: data => enqueue("workspace-plot", data)
    }});
})();
