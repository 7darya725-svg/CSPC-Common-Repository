from pathlib import Path
import pandas as pd


def main() -> None:
    here = Path(__file__).parent
    events_path = here / "results" / "events.csv"
    out_path = here / "results" / "report.txt"

    df = pd.read_csv(events_path)
    lines = ["Earthquake Summary Report", "=" * 24]

    for _, row in df.iterrows():
        lines.append(
            f"{row['event']}: t_P={row['t_p_s']:.2f} s, t_S={row['t_s_s']:.2f} s, "
            f"R={row['R_km']:.2f} km, PGV={row['PGV_cm_s']:.6f} cm/s, M={row['magnitude']:.3f}"
        )

    closest = df.loc[df["R_km"].idxmin()]
    strongest = df.loc[df["magnitude"].idxmax()]
    lines.append("")
    lines.append(f"Closest earthquake: {closest['event']} (R = {closest['R_km']:.2f} km)")
    lines.append(f"Strongest earthquake: {strongest['event']} (M = {strongest['magnitude']:.3f})")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
