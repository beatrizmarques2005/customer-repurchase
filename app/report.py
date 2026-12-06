"""One-page PDF of a forecast, for the account manager (matplotlib only, no extra dependency)."""
import datetime as dt
import io
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from i18n import date, tr  # noqa: E402
from theme import ASSETS, PALETTES  # noqa: E402

INK, MUTED, ORANGE = "#1F1F1F", "#6B6B6B", "#FF7A21"


def eur(value: float) -> str:
    return f"€{value:,.0f}".replace(",", " ")


def forecast_pdf(purchase: dict, customer_text: str, probability: float, decision: int, spend: float,
                 spend_range: tuple[float, float] | None, action: tuple[str, str], sentence: str, drivers) -> bytes:
    """A4 page: logo, customer, the two answers, the recommended action and the drivers of the probability."""
    colours = PALETTES["light"]
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")

    logo = fig.add_axes([0.07, 0.905, 0.36, 0.065])
    logo.imshow(mpimg.imread(ASSETS / "logo_light.png"))
    logo.axis("off")
    fig.text(0.93, 0.945, tr("Repurchase forecast", "Previsão de recompra"), ha="right", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.93, 0.925, dt.date.today().strftime("%d/%m/%Y"), ha="right", fontsize=9, color=MUTED)
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.895, 0.895], color=ORANGE, linewidth=3))

    y = 0.86
    fig.text(0.07, y, tr("Customer", "Cliente") + f" {purchase['customer_id']} · " + tr("purchase of", "compra de") +
             f" {date(purchase['purchase_date'])} · {eur(purchase['Total a Pagar'])}", fontsize=11, fontweight="bold", color=INK)
    for line in textwrap.wrap(customer_text, 105):
        y -= 0.02
        fig.text(0.07, y, line, fontsize=9, color=MUTED)

    y -= 0.06
    fig.text(0.07, y + 0.012, tr("RETURN PROBABILITY · 90 DAYS", "PROBABILIDADE DE VOLTAR · 90 DIAS"), fontsize=8, color=MUTED)
    fig.text(0.07, y - 0.035, f"{probability:.0%}", fontsize=30, fontweight="bold", color=INK)
    fig.text(0.07, y - 0.06, tr("Will return" if decision else "Unlikely to return",
                                "Vai voltar" if decision else "Pouco provável que volte"),
             fontsize=10, fontweight="bold", color=colours["pos"] if decision else colours["neg"])
    fig.text(0.52, y + 0.012, tr("EXPECTED SPEND · 90 DAYS", "GASTO ESPERADO · 90 DIAS"), fontsize=8, color=MUTED)
    fig.text(0.52, y - 0.035, eur(spend), fontsize=30, fontweight="bold", color=INK)
    if spend_range:
        prefix = tr("If they return: ", "Se voltar: ") if decision else tr("At stake if won back: ", "Em jogo se recuperado: ")
        fig.text(0.52, y - 0.06, prefix + f"{eur(spend_range[0])} – {eur(spend_range[1])}", fontsize=10, color=MUTED)

    y -= 0.12
    fig.add_artist(plt.Rectangle((0.07, y - 0.075), 0.86, 0.1, color=colours["soft"], transform=fig.transFigure))
    fig.add_artist(plt.Rectangle((0.07, y - 0.075), 0.006, 0.1, color=ORANGE, transform=fig.transFigure))
    fig.text(0.095, y + 0.005, tr("RECOMMENDED ACTION", "AÇÃO RECOMENDADA"), fontsize=8, color=ORANGE, fontweight="bold")
    fig.text(0.095, y - 0.018, action[0], fontsize=12, fontweight="bold", color=INK)
    for i, line in enumerate(textwrap.wrap(action[1], 100)[:3]):
        fig.text(0.095, y - 0.038 - i * 0.016, line, fontsize=9, color=INK)

    y -= 0.12
    fig.text(0.07, y, tr("WHY THIS PROBABILITY?", "PORQUÊ ESTA PROBABILIDADE?"), fontsize=8, color=MUTED, fontweight="bold")
    for i, line in enumerate(textwrap.wrap(sentence, 105)[:3]):
        fig.text(0.07, y - 0.02 - i * 0.016, line, fontsize=9.5, color=INK)

    table = drivers.iloc[::-1]
    axes = fig.add_axes([0.42, 0.12, 0.5, y - 0.2])
    values = table["shap"] * 100
    axes.barh(table["label"], values, color=[colours["pos"] if v > 0 else colours["neg"] for v in values], height=0.6)
    axes.axvline(0, color=MUTED, linewidth=0.8)
    for spine in ("top", "right", "left"):
        axes.spines[spine].set_visible(False)
    axes.tick_params(labelsize=8.5, colors=INK, length=0)
    axes.set_xlabel(tr("Effect on the probability (percentage points)", "Efeito na probabilidade (pontos percentuais)"),
                    fontsize=8, color=MUTED)
    reach = max(abs(values).max() * 1.35, 1)
    axes.set_xlim(-reach, reach)
    for position, value in enumerate(values):
        axes.text(value + (0.02 * reach if value > 0 else -0.02 * reach), position, f"{value:+.1f}",
                  va="center", ha="left" if value > 0 else "right", fontsize=8, color=INK)

    fig.text(0.5, 0.04, "Everything & Then Some, Ltd. · " + tr("Repurchase Intelligence", "Inteligência de Recompra") +
             " · " + tr("model forecast, not a commitment", "previsão do modelo, não um compromisso"),
             ha="center", fontsize=7.5, color=MUTED)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf")
    plt.close(fig)
    return buffer.getvalue()
