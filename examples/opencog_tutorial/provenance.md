# Two-step task: source and coding audit

The input is the OpenCogData subset of the [2 × 2 covariance matrices](https://brain-body-cognition.github.io/outputs/covariance-matrices-2x2/) archive (CC BY 4.0; pinned CSV SHA-256 `dafdb90a4f9170d2ee5dbaffd180d63a1fd2b9a4741767a0a32ccb4dd50f4fb5`). Each row describes the same interaction: first-stage choice repetition as a function of whether the previous choice was rewarded and whether the previous transition was common or rare. The data are study-level summaries, not participant records. OpenCogData is the discovery catalogue.

## Source coding

The harmonised contrast is

`P(stay|rewarded,common) − P(stay|rewarded,rare) − P(stay|unrewarded,common) + P(stay|unrewarded,rare)`.

Two matrices have inverted common/rare labels in the pinned archive. We reverse their archived contrast signs in the tutorial only; the covariance archive itself is unchanged.

- Decker matrix `m_fbd13ee13b5f` (columns labelled loss, win; rare, common) and Potter `m_23f4fe408bdc` (Rewarded, Unrewarded; Common, Rare) both originate in the Hartley lab's [developmental two-step replication repository](https://github.com/hartleylabnyu/online_two_step_replication/tree/f0a561ef15b7b55e1956669cc507a03226e1d269). The original [Decker data preparation, lines 231–255](https://github.com/hartleylabnyu/online_two_step_replication/blob/f0a561ef15b7b55e1956669cc507a03226e1d269/analysis_code_and_data/mbmf_analyze_all_datasets.R#L231-L255) and [Potter preparation, lines 361–385](https://github.com/hartleylabnyu/online_two_step_replication/blob/f0a561ef15b7b55e1956669cc507a03226e1d269/analysis_code_and_data/mbmf_analyze_all_datasets.R#L361-L385) rename `lastwin` and `lasttransR`, then map ascending numeric levels to No Reward/Reward and common/rare. Thus `lasttransR=-1` means common, and `+1` rare. Raw previous-transition frequencies provide an independent check (Decker −1:10,575, +1:4,433; Potter −1:6,984, +1:3,027). Recomputing participant-level cell means directly from the source .dat files gives the following corrected estimates. The contrast SD, RMS reference SD and κ are invariant to reversing the interaction.
- Feher da Silva & Hare matrices `m_77e4bd6de624` (magic carpet) and `m_babed34eb5f8` (spaceship). Their [source regression script, lines 85–119](https://github.com/carolfs/muddled_models/blob/4567763780a2c596fd6510af720ec468a8214a8f/analyses_simulations/logistic_regression_human_data.py#L85-L119) constructs previous reward and common transition as 0/1 indicators and stay from consecutive identical choices after removing slow trials. The 24 and 21 participants are the distinct task cohorts reported in the paper. Recomputing the archived participant cell summaries reproduces both matrix interactions. The magic-carpet cohort exhibits a large contrast (0.669 probability units), consistent with the paper's detailed task instructions.
- Seow matrix `m_de2fda7a7e4f`: the [OSF source analysis](https://osf.io/mx9kf/) (`SeowEtAl_TwoStepAnalysisOSF.R`, lines 248–251 and 272–280) maps previous transition 1 to common, 2 to rare and previous hit 1 to rewarded, 0 to unrewarded, exactly matching the archive.

| Matrix | Original archive contrast | Harmonised contrast | Original signed t | Harmonised signed t |
|---|---:|---:|---:|---:|
| Decker | −.100388 | +.100388 | −4.313580 | +4.313580 |
| Potter | −.158897 | +.158897 | −4.249643 | +4.249643 |
| da Silva, magic carpet | +.668690 | +.668690 | +6.483274 | +6.483274 |
| da Silva, spaceship | +.037989 | +.037989 | +1.375867 | +1.375867 |
| Seow | +.101662 | +.101662 | +5.220373 | +5.220373 |

Participant-level reconstructions (in harmonised order rewarded/common, rewarded/rare, unrewarded/common, unrewarded/rare):

| Sample | n | Mean cells | RMS SD | Contrast SD |
|---|---:|---|---:|---:|
| Decker | 80 | .744287, .702314, .623321, .681737 | .181959 | .208157 |
| Potter | 74 | .705048, .648751, .564526, .667125 | .202146 | .321646 |
| da Silva, magic carpet | 24 | .801286, .473096, .481096, .821597 | .214860 | .505285 |
| da Silva, spaceship | 21 | .526836, .514176, .498375, .523704 | .081760 | .126528 |

## Sample selection and independence

- Decker and Potter are distinct cohorts, each supplied once via the Nussenbaum et al. published reanalysis repository. Potter's released data contain 74 complete four-cell IDs; its paper uses a smaller analytic sample, and the released files do not identify the original inclusion mask. The tutorial estimates the released-data effect.
- The two da Silva & Hare task variants are separate cohorts (24 and 21); Seow is a separate cohort of 192.
- The remaining archive matches were not used: Shahar’s two measurements repeat the same cohort and its released numeric transition coding is not explicit in the extraction record; Castro-Rodrigues compares task versions and instruction/clinical groups with different experimental conventions; Navidi examines a different beneficiary manipulation. This is a selected worked example, not a comprehensive meta-analysis.

All five samples are fully within-person 2 × 2 contrasts. The signed test is recomputed from the participant contrast mean and SD with n−1 error df, independent of the trial-level regression analyses in the original papers. The tutorial does not treat multiple sessions or multiple outcomes as independent studies.
