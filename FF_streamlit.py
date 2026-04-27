import streamlit as st
import csv
import io
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation, PillowWriter
import tempfile, os

# ── Pàgina ────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Forest Fire Simulator", page_icon="🔥", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
h1, h2, h3 { font-family: 'Syne', sans-serif; font-weight: 800; letter-spacing: -0.03em; }
code, pre, .stCode { font-family: 'Space Mono', monospace; }
.stApp { background: #0f0f0f; color: #f0ece0; }
section[data-testid="stSidebar"] { background: #1a1a1a; border-right: 1px solid #2a2a2a; }
.stButton > button {
    background: #e8401c; color: #fff; border: none;
    border-radius: 2px; font-family: 'Space Mono', monospace;
    font-weight: 700; letter-spacing: 0.05em; padding: 0.5rem 1.5rem;
    transition: background 0.2s;
}
.stButton > button:hover { background: #ff5533; }
.stSlider > div > div > div { background: #e8401c !important; }
.stFileUploader { border: 1px dashed #333; border-radius: 4px; padding: 0.5rem; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
INTACT, HUMIT, CREMANT, CREMAT = 0, 1, 2, 3
CMAP  = mcolors.ListedColormap(['#3a5a40', '#4fc3f7', '#ff6b35', '#555555'])
NORM  = mcolors.BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], CMAP.N)
LEGEND = [
    mpatches.Patch(color='#3a5a40', label='Intacte'),
    mpatches.Patch(color='#4fc3f7', label='Humit'),
    mpatches.Patch(color='#ff6b35', label='Cremant'),
    mpatches.Patch(color='#555555', label='Cremat'),
]

# ── Lector IDRISI ─────────────────────────────────────────────────────────────
def load_img(file_obj) -> np.ndarray:
    content = file_obj.read().decode('utf-8')
    reader  = csv.reader(io.StringIO(content))
    rows = [
        [float(v) for v in row]
        for row in reader
        if row and any(v.strip() for v in row)
    ]
    n_cols = len(rows[0])
    rows   = [r for r in rows if len(r) == n_cols]
    return np.array(rows, dtype=np.float32)

# ── Classe ForestFireCA ───────────────────────────────────────────────────────
class ForestFireCA:
    def __init__(self, vegetation, humidity, wind_schedule=None, wind_strength=0.5,
                 veinatge="Moore", frontera="fixa"):
        self.rows, self.cols = vegetation.shape
        self.veg        = vegetation.copy().astype(float)
        self.hum        = humidity.copy().astype(float)
        self.fire_state = np.full((self.rows, self.cols), INTACT, dtype=int)
        self.burn_time  = np.zeros((self.rows, self.cols), dtype=float)
        self.hum_left   = humidity.copy().astype(float)
        self.time       = 0.0
        self.history    = []
        self.wind_schedule = wind_schedule or []
        self.wind_strength = wind_strength
        self.veins      = self._defineix_veinatge(veinatge)
        self.frontera   = frontera
        self._active: set = set()

    def _aplica_frontera(self, r, c):
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return r, c, True
        return r, c, False

    def _defineix_veinatge(self, tipus):
        if tipus == 'Von_Neumann': return [(-1,0),(1,0),(0,-1),(0,1)]
        if tipus == 'Moore':       return [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
        return [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

    def ignite(self, row, col):
        if self.fire_state[row, col] == INTACT and self.veg[row, col] > 0:
            self.fire_state[row, col] = CREMANT
            self.burn_time[row, col]  = self.time
            self._active.add((row, col))

    def _current_wind(self):
        wind = np.array([0., 0.])
        for (t0, wv) in self.wind_schedule:
            if self.time >= t0:
                wind = np.asarray(wv, dtype=float)
        return wind

    def _spread_prob(self, dr, dc, wind, elev_target=0.0):
        base = 1.0 / (1.0 + (dr**2 + dc**2)**0.5)
        if np.linalg.norm(wind) > 1e-9:
            d  = np.array([dr, dc], dtype=float); d /= np.linalg.norm(d)
            wn = wind / np.linalg.norm(wind)
            base *= 1.0 + self.wind_strength * float(np.dot(d, wn))
        return max(0., min(base, 1.))

    def step(self):
        wind = self._current_wind()
        new_state  = self.fire_state.copy()
        new_hum    = self.hum_left.copy()
        new_active = set()
        candidates = set()
        for (r, c) in self._active:
            candidates.add((r, c))
            for (dr, dc) in self.veins:
                nr, nc, valid = self._aplica_frontera(r+dr, c+dc)
                if valid: candidates.add((nr, nc))
        for (r, c) in candidates:
            state = self.fire_state[r, c]
            if state == CREMANT:
                if self.time - self.burn_time[r, c] >= self.veg[r, c]:
                    new_state[r, c] = CREMAT
                else:
                    new_active.add((r, c))
                    for (dr, dc) in self.veins:
                        nr, nc, valid = self._aplica_frontera(r+dr, c+dc)
                        if not valid or self.fire_state[nr, nc] != INTACT: continue
                        if np.random.random() < self._spread_prob(dr, dc, wind):
                            if new_hum[nr, nc] > 0:
                                new_hum[nr, nc] -= 1; new_state[nr, nc] = HUMIT
                            else:
                                new_state[nr, nc] = CREMANT
                                self.burn_time[nr, nc] = self.time
                                new_active.add((nr, nc))
            elif state == HUMIT:
                pressed = any(
                    self.fire_state[self._aplica_frontera(r+dr, c+dc)[0],
                                    self._aplica_frontera(r+dr, c+dc)[1]] == CREMANT
                    for (dr, dc) in self.veins
                    if self._aplica_frontera(r+dr, c+dc)[2]
                )
                if pressed:
                    if new_hum[r, c] > 0:
                        new_hum[r, c] -= 1; new_active.add((r, c))
                    else:
                        new_state[r, c] = CREMANT
                        self.burn_time[r, c] = self.time
                        new_active.add((r, c))
        self.fire_state = new_state; self.hum_left = new_hum
        self._active = new_active; self.time += 1.
        self.history.append(self.fire_state.copy())

    def run_until_done(self, max_steps=300):
        self.history.append(self.fire_state.copy())
        while self._active and len(self.history) <= max_steps:
            self.step()
        return self.time


class ForestFireCA2(ForestFireCA):
    def __init__(self, vegetation, humidity, wind_schedule=None, wind_strength=0.5,
                 veinatge="Moore", frontera="fixa",
                 temperature=None, elevation=None, temp_ref=20., elev_strength=0.003):
        super().__init__(vegetation, humidity, wind_schedule, wind_strength, veinatge, frontera)
        self.temperature  = temperature.copy().astype(float) if temperature is not None else np.zeros_like(self.veg)
        self.elevation    = elevation.copy().astype(float)   if elevation   is not None else np.zeros_like(self.veg)
        self.temp_ref     = float(temp_ref)
        self.elev_strength = float(elev_strength)

    def _hum_decrease(self, r, c):
        return max(1, round(self.temperature[r, c] / self.temp_ref))

    def _spread_prob(self, dr, dc, wind, elev_target=0.):
        base = super()._spread_prob(dr, dc, wind)
        return max(0., min(base / (1. + self.elev_strength * elev_target), 1.))

    def step(self):
        wind = self._current_wind()
        new_state  = self.fire_state.copy()
        new_hum    = self.hum_left.copy()
        new_active = set()
        candidates = set()
        for (r, c) in self._active:
            candidates.add((r, c))
            for (dr, dc) in self.veins:
                nr, nc, valid = self._aplica_frontera(r+dr, c+dc)
                if valid: candidates.add((nr, nc))
        for (r, c) in candidates:
            state = self.fire_state[r, c]
            if state == CREMANT:
                if self.time - self.burn_time[r, c] >= self.veg[r, c]:
                    new_state[r, c] = CREMAT
                else:
                    new_active.add((r, c))
                    for (dr, dc) in self.veins:
                        nr, nc, valid = self._aplica_frontera(r+dr, c+dc)
                        if not valid or self.fire_state[nr, nc] != INTACT: continue
                        p = self._spread_prob(dr, dc, wind, elev_target=self.elevation[nr, nc])
                        if np.random.random() < p:
                            if new_hum[nr, nc] > 0:
                                new_hum[nr, nc] -= 1; new_state[nr, nc] = HUMIT
                            else:
                                new_state[nr, nc] = CREMANT
                                self.burn_time[nr, nc] = self.time
                                new_active.add((nr, nc))
            elif state == HUMIT:
                pressed = any(
                    self.fire_state[self._aplica_frontera(r+dr, c+dc)[0],
                                    self._aplica_frontera(r+dr, c+dc)[1]] == CREMANT
                    for (dr, dc) in self.veins
                    if self._aplica_frontera(r+dr, c+dc)[2]
                )
                if pressed:
                    new_hum[r, c] = max(0, new_hum[r, c] - self._hum_decrease(r, c))
                    new_active.add((r, c))
                    if new_hum[r, c] <= 0:
                        new_state[r, c] = CREMANT
                        self.burn_time[r, c] = self.time
        self.fire_state = new_state; self.hum_left = new_hum
        self._active = new_active; self.time += 1.
        self.history.append(self.fire_state.copy())


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🔥 Forest Fire Simulator")
st.markdown("---")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Capes d'entrada")

    veg_file  = st.file_uploader("Vegetació (.img)",   type="img", key="veg")
    hum_file  = st.file_uploader("Humitat (.img)",     type="img", key="hum")
    temp_file = st.file_uploader("Temperatura (.img)", type="img", key="temp")
    elev_file = st.file_uploader("Elevació (.img)",    type="img", key="elev")

    st.markdown("---")
    st.markdown("## Paràmetres")

    wind_dir = st.selectbox("Direcció del vent", ["N","NE","E","SE","S","SO","O","NO","Cap (isotropic)"], index=3)
    wind_str = st.slider("Força del vent", 0.0, 1.0, 0.65, 0.05)
    veinatge = st.selectbox("Veïnatge", ["Moore","Von_Neumann"], index=0)

    use_ca2  = temp_file is not None or elev_file is not None
    if use_ca2:
        st.markdown("**Paràmetres ForestFireCA2**")
        temp_ref   = st.slider("Temp. referència (°C)", 5.0, 40.0, 20.0, 1.0)
        elev_str   = st.slider("Força elevació", 0.0, 0.01, 0.003, 0.0005, format="%.4f")
    else:
        temp_ref, elev_str = 20.0, 0.003

    st.markdown("---")
    st.markdown("## Punt d'ignició")
    ign_row = st.number_input("Fila", 0, 99, 50)
    ign_col = st.number_input("Columna", 0, 99, 50)

    max_steps = st.slider("Màxim de passos", 50, 1000, 300, 50)
    run_btn   = st.button("▶ Simular")

# ── Opcions de vent ───────────────────────────────────────────────────────────
_wind_opts = {
    "N": np.array([-1.,0.]), "NE": np.array([-1.,1.])/np.sqrt(2),
    "E": np.array([0.,1.]),  "SE": np.array([1.,1.])/np.sqrt(2),
    "S": np.array([1.,0.]),  "SO": np.array([1.,-1.])/np.sqrt(2),
    "O": np.array([0.,-1.]), "NO": np.array([-1.,-1.])/np.sqrt(2),
    "Cap (isotropic)": np.array([0.,0.]),
}

# ── Simulació ─────────────────────────────────────────────────────────────────
if run_btn:
    if veg_file is None or hum_file is None:
        st.error("⚠️ Cal carregar almenys les capes de vegetació i humitat.")
    else:
        veg  = load_img(veg_file)
        hum  = load_img(hum_file)
        temp = load_img(temp_file) if temp_file else None
        elev = load_img(elev_file) if elev_file else None

        if veg[ign_row, ign_col] <= 0:
            st.warning(f"⚠️ La cel·la ({ign_row}, {ign_col}) no té vegetació. Tria un altre punt.")
        else:
            sched = [(0, _wind_opts[wind_dir])]
            with st.spinner("Simulant..."):
                if use_ca2:
                    ca = ForestFireCA2(veg, hum, wind_schedule=sched, wind_strength=wind_str,
                                       veinatge=veinatge, temperature=temp, elevation=elev,
                                       temp_ref=temp_ref, elev_strength=elev_str)
                else:
                    ca = ForestFireCA(veg, hum, wind_schedule=sched,
                                      wind_strength=wind_str, veinatge=veinatge)
                ca.ignite(ign_row, ign_col)
                ca.run_until_done(max_steps=max_steps)

            n = len(ca.history)
            st.success(f"Simulació completada: {n} passos")
            classe = "ForestFireCA2" if use_ca2 else "ForestFireCA"
            st.caption(f"Model: {classe} · Vent: {wind_dir} ({wind_str:.2f}) · Veïnatge: {veinatge}")

            # ── Slider de pas ────────────────────────────────────────────────
            hora = st.slider("Hora", 0, n-1, 0, key="hora_sld")

            def render_frame(idx):
                fig, ax = plt.subplots(figsize=(6, 6), facecolor='#0f0f0f')
                ax.imshow(ca.history[idx], cmap=CMAP, norm=NORM,
                          origin='upper', interpolation='nearest')
                wv = _wind_opts[wind_dir]
                if np.linalg.norm(wv) > 1e-9:
                    cx, cy, lng = 10, 88, 8
                    wn = wv / np.linalg.norm(wv)
                    ax.annotate('', xy=(cx+wn[1]*lng, cy+wn[0]*lng), xytext=(cx, cy),
                                arrowprops=dict(arrowstyle='->', color='white', lw=2.5))
                ax.set_title(f"Hora {idx} / {n-1}", color='#f0ece0', fontsize=12,
                             fontfamily='monospace')
                ax.axis('off')
                fig.legend(handles=LEGEND, loc='lower center', ncol=4,
                           fontsize=9, bbox_to_anchor=(0.5, 0.02),
                           facecolor='#1a1a1a', labelcolor='#f0ece0', edgecolor='none')
                plt.tight_layout()
                return fig

            st.pyplot(render_frame(hora))

            # ── 6 instantànies ───────────────────────────────────────────────
            st.markdown("### 6 instantànies")
            idxs = np.linspace(0, n-1, 6, dtype=int)
            fig2, axes = plt.subplots(2, 3, figsize=(14, 9), facecolor='#0f0f0f')
            for i, idx in enumerate(idxs):
                ax = axes.flatten()[i]
                ax.imshow(ca.history[idx], cmap=CMAP, norm=NORM,
                          origin='upper', interpolation='nearest')
                ax.set_title(f"Hora {idx}", color='#f0ece0', fontsize=10,
                             fontfamily='monospace')
                ax.axis('off')
            fig2.legend(handles=LEGEND, loc='lower center', ncol=4,
                        fontsize=10, bbox_to_anchor=(0.5, 0.01),
                        facecolor='#1a1a1a', labelcolor='#f0ece0', edgecolor='none')
            plt.tight_layout()
            st.pyplot(fig2)

            # ── GIF ──────────────────────────────────────────────────────────
            st.markdown("### Exportar GIF")
            if st.button("🎞 Generar GIF"):
                with st.spinner("Generant GIF..."):
                    fig_g, ax_g = plt.subplots(figsize=(6,6), facecolor='#0f0f0f')
                    im_g  = ax_g.imshow(ca.history[0], cmap=CMAP, norm=NORM,
                                        origin='upper', interpolation='nearest')
                    ax_g.axis('off')
                    ttl_g = ax_g.set_title('Hora 0', color='#f0ece0',
                                           fontsize=12, fontfamily='monospace')

                    def upd(fr):
                        im_g.set_data(ca.history[fr])
                        ttl_g.set_text(f'Hora {fr}')
                        return im_g, ttl_g

                    anim = FuncAnimation(fig_g, upd, frames=n, interval=120, blit=False)
                    tmp  = tempfile.NamedTemporaryFile(suffix='.gif', delete=False)
                    anim.save(tmp.name, writer=PillowWriter(fps=8))
                    plt.close(fig_g)
                    with open(tmp.name, 'rb') as f:
                        st.download_button("⬇ Descarregar GIF", f.read(),
                                           file_name="incendi.gif", mime="image/gif")
                    os.unlink(tmp.name)