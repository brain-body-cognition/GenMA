"""How participant count and trial averaging affect paired-study power."""
from genma.power import design_power, paired_measurement_parameters, required_sample_size


def main():
    # Example in milliseconds: 30ms raw paired effect, stable population SD
    # 100ms with correlation 0.8, independent trial error SD 200ms.
    print("Trials/condition   delta   kappa   n=30    n=60    n=120   n for 80%")
    for m in [5, 10, 25, 50, 100, 200]:
        delta, kappa = paired_measurement_parameters(30, 100, .8, 200, m)
        p = [design_power("paired", n, delta, kappa) for n in (30, 60, 120)]
        n80 = required_sample_size("paired", delta, kappa)
        print(f"{m:>16}   {delta:.3f}   {kappa:.3f}   {p[0]:.3f}   {p[1]:.3f}   {p[2]:.3f}   {n80:>4}")


if __name__ == "__main__":
    main()
