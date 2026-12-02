/* One Plotly operation in flight per graph, with only the newest pose pending. */
(function () {
    "use strict";
    const renderers = new Map();

    function enqueue(id, data) {
        if (!data) return window.dash_clientside.no_update;
        let state = renderers.get(id);
        if (!state) {
            state = {pending: null, running: false};
            renderers.set(id, state);
        }
        state.pending = data;
        if (!state.running) {
            state.running = true;
            requestAnimationFrame(() => drain(id, state));
        }
        return window.dash_clientside.no_update;
    }

    async function drain(id, state) {
        const graph = document.querySelector(`#${id} .js-plotly-plot`);
        if (!graph || !graph.data || !window.Plotly) {
            // Initial graph mounting can finish after the first pose arrives.
            setTimeout(() => drain(id, state), 50);
            return;
        }
        const data = state.pending;
        state.pending = null;
        try {
            const traces = data.empty ? [] : data.traces;
            if (data.empty || graph.data.length !== traces.length) {
                const layout = Object.assign({}, graph.layout, {
                    annotations: data.empty ? [{
                        text: data.status || "No verified pose",
                        x: 0.5, y: 0.5, xref: "paper", yref: "paper",
                        showarrow: false, font: {color: "#fda4af", size: 15}
                    }] : []
                });
                await Plotly.react(graph, traces.map(trace =>
                    Object.assign({type: "scatter3d"}, trace)), layout);
            } else {
                await Plotly.restyle(graph, {
                    x: traces.map(trace => trace.x),
                    y: traces.map(trace => trace.y),
                    z: traces.map(trace => trace.z)
                }, traces.map((_, index) => index));
            }
        } catch (error) {
            console.error("Kinematics plot update failed", error);
        } finally {
            if (state.pending) {
                requestAnimationFrame(() => drain(id, state));
            } else {
                state.running = false;
            }
        }
    }

    window.dash_clientside = Object.assign({}, window.dash_clientside, {
        kinematics: {
            render_fk: data => enqueue("fk-plot", data),
            render_ik: data => enqueue("ik-plot", data)
        }
    });
})();
