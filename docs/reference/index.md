# Package index

## Front door

The main fitter, its formula surface, and the mode / family helpers.

- [`print(`*`<tulpa_factor_fit>`*`)`](https://gillescolling.com/tulpa/reference/tulpa.md)
  [`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md) : Fit
  a tulpa model
- [`tulpa_parse_formula()`](https://gillescolling.com/tulpa/reference/tulpa_parse_formula.md)
  [`print(`*`<tulpa_parsed_formula>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_parse_formula.md)
  : Parse a mixed-model formula
- [`findbars()`](https://gillescolling.com/tulpa/reference/findbars.md)
  [`nobars()`](https://gillescolling.com/tulpa/reference/findbars.md) :
  Bar terms of a formula's parse tree
- [`inference_mode_info()`](https://gillescolling.com/tulpa/reference/inference_mode_info.md)
  : Print inference mode information
- [`validate_mode()`](https://gillescolling.com/tulpa/reference/validate_mode.md)
  : Validate that a fit used the expected mode
- [`tulpa_family()`](https://gillescolling.com/tulpa/reference/tulpa_family.md)
  [`print(`*`<tulpa_family>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_family.md)
  : Construct a minimal tulpa_family for simulation
- [`family_names()`](https://gillescolling.com/tulpa/reference/family_names.md)
  : Supported R-level family names
- [`tulpa_gaussian()`](https://gillescolling.com/tulpa/reference/tulpa_gaussian.md)
  : Fit a Gaussian linear model via tulpa's generic engine
- [`tulpa_build_model_data()`](https://gillescolling.com/tulpa/reference/tulpa_build_model_data.md)
  : Build model matrices from a parsed formula
- [`tulpa_simulate()`](https://gillescolling.com/tulpa/reference/tulpa_simulate.md)
  [`print(`*`<tulpa_simulate>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_simulate.md)
  : Simulate data from a tulpa model

## Tier 2 – structured approximations

Laplace, nested Laplace, and the free-Sigma random-effect backends.

- [`tulpa_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_laplace.md)
  : Fit a model via Laplace approximation
- [`tulpa_laplace_beta()`](https://gillescolling.com/tulpa/reference/tulpa_laplace_beta.md)
  : Fit a beta-regression model via Laplace, estimating the precision
- [`print(`*`<tulpa_nested_laplace>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md)
  [`tulpa_nested_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md)
  : Nested Laplace approximation for latent Gaussian models
- [`print(`*`<tulpa_nested_laplace_joint>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md)
  [`print(`*`<tulpa_nested_laplace_joint_multi>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md)
  [`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md)
  : Joint multi-likelihood nested Laplace approximation
- [`fit_st_nested()`](https://gillescolling.com/tulpa/reference/fit_st_nested.md)
  [`print(`*`<tulpa_st_nested>`*`)`](https://gillescolling.com/tulpa/reference/fit_st_nested.md)
  : Fit an additive spatiotemporal GLM by nested Laplace
- [`tulpa_hyper_grid()`](https://gillescolling.com/tulpa/reference/tulpa_hyper_grid.md)
  : Outer hyperparameter-grid integration with a user-supplied inner fit
- [`tulpa_re_cov_nested()`](https://gillescolling.com/tulpa/reference/tulpa_re_cov_nested.md)
  : Nested-Laplace integration over random-effect covariances
- [`tulpa_re_aghq()`](https://gillescolling.com/tulpa/reference/tulpa_re_aghq.md)
  : Adaptive Gauss-Hermite refinement of a grouped random-effect
  covariance
- [`tulpa_re_em()`](https://gillescolling.com/tulpa/reference/tulpa_re_em.md)
  : Grouped random effects by Laplace-EM on a per-group oracle
- [`tulpa_re_cov_update()`](https://gillescolling.com/tulpa/reference/tulpa_re_cov_update.md)
  : Closed-form covariance update of a grouped random-effect EM
- [`tulpa_latent_ascent()`](https://gillescolling.com/tulpa/reference/tulpa_latent_ascent.md)
  : Block-coordinate ascent for a grouped model with a shared field and
  latent factors
- [`tulpa_eb()`](https://gillescolling.com/tulpa/reference/tulpa_eb.md)
  : Empirical-Bayes random-effect covariances
- [`tulpa_em_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_em_laplace.md)
  : Fit a latent-variable model via EM + Laplace approximation
- [`tulpa_em_mc()`](https://gillescolling.com/tulpa/reference/tulpa_em_mc.md)
  : Generic Monte-Carlo EM driver
- [`agq_fit()`](https://gillescolling.com/tulpa/reference/agq_fit.md) :
  Adaptive Gauss-Hermite quadrature for one-RE GLMMs
- [`tulpa_gauss_hermite()`](https://gillescolling.com/tulpa/reference/tulpa_gauss_hermite.md)
  : Gauss-Hermite rule for the standard normal
- [`fit_spde()`](https://gillescolling.com/tulpa/reference/fit_spde.md)
  : Fit a spatial model using SPDE Laplace approximation
- [`tulpa_ep()`](https://gillescolling.com/tulpa/reference/tulpa_ep.md)
  : Expectation-Propagation fit for a GLM
- [`tulpa_multinomial()`](https://gillescolling.com/tulpa/reference/tulpa_multinomial.md)
  [`print(`*`<tulpa_multinomial>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_multinomial.md)
  : Multinomial (nominal K-class) logistic regression via Laplace
- [`tulpa_ordinal()`](https://gillescolling.com/tulpa/reference/tulpa_ordinal.md)
  [`coef(`*`<tulpa_ordinal>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_ordinal.md)
  [`print(`*`<tulpa_ordinal>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_ordinal.md)
  : Ordinal (ordered K-class) cumulative-logit regression via Laplace

## Sampling and bias correction

- [`imh_laplace()`](https://gillescolling.com/tulpa/reference/imh_laplace.md)
  : Independence Metropolis-Hastings with Laplace proposal

- [`tulpa_gibbs()`](https://gillescolling.com/tulpa/reference/tulpa_gibbs.md)
  : Fit via Polya-Gamma Gibbs sampler

- [`tulpa_rpg()`](https://gillescolling.com/tulpa/reference/tulpa_rpg.md)
  : Draw Polya-Gamma random variates

- [`tulpa_re_cov_gibbs()`](https://gillescolling.com/tulpa/reference/tulpa_re_cov_gibbs.md)
  : Gibbs estimation of random-effect covariances (exact-target debias)

- [`tulpa_nuts_beta()`](https://gillescolling.com/tulpa/reference/tulpa_nuts_beta.md)
  : Fit a beta-regression model via NUTS (joint sampling of beta +
  log_phi)

- [`tulpa_nuts_spde()`](https://gillescolling.com/tulpa/reference/tulpa_nuts_spde.md)
  : Sample an SPDE GLM via NUTS, optionally jointly over Matern hypers

- [`tulpa_tgmrf()`](https://gillescolling.com/tulpa/reference/tulpa_tgmrf.md)
  : Fit a custom tgmrf latent block

- [`tgmrf()`](https://gillescolling.com/tulpa/reference/tgmrf.md)
  [`print(`*`<tgmrf>`*`)`](https://gillescolling.com/tulpa/reference/tgmrf.md)
  [`summary(`*`<tgmrf>`*`)`](https://gillescolling.com/tulpa/reference/tgmrf.md)
  : User-defined GMRF latent block

- [`tgmrf_cpp()`](https://gillescolling.com/tulpa/reference/tgmrf_cpp.md)
  : User-defined GMRF latent block, compiled C++ backend

- [`tulpa_cache_dir()`](https://gillescolling.com/tulpa/reference/tulpa_cache_dir.md)
  [`tulpa_cache_clear()`](https://gillescolling.com/tulpa/reference/tulpa_cache_dir.md)
  :

  Cache of
  [`tgmrf_cpp()`](https://gillescolling.com/tulpa/reference/tgmrf_cpp.md)-compiled
  DLLs

- [`mala()`](https://gillescolling.com/tulpa/reference/mala.md) :
  Metropolis-adjusted Langevin algorithm (MALA)

- [`tulpa_integrator()`](https://gillescolling.com/tulpa/reference/tulpa_integrator.md)
  : Select the symplectic integrator for HMC and NUTS

- [`with_tulpa_integrator()`](https://gillescolling.com/tulpa/reference/with_tulpa_integrator.md)
  : Run an expression under a chosen symplectic integrator

## Other approximations

- [`pathfinder()`](https://gillescolling.com/tulpa/reference/pathfinder.md)
  : Pathfinder: variational warm-start via L-BFGS + ELBO scoring
- [`bridge_sampling()`](https://gillescolling.com/tulpa/reference/bridge_sampling.md)
  : Bridge sampling for marginal likelihood

## Latent structure

Spatial, temporal, and varying-coefficient constructors.

- [`spatial()`](https://gillescolling.com/tulpa/reference/spatial.md)
  [`print(`*`<tulpa_spatial_field_fit>`*`)`](https://gillescolling.com/tulpa/reference/spatial.md)
  [`print(`*`<tulpa_spatial_field>`*`)`](https://gillescolling.com/tulpa/reference/spatial.md)
  : Areal spatially varying coefficient field
- [`spatial_car()`](https://gillescolling.com/tulpa/reference/spatial_car.md)
  : CAR / ICAR spatial structure
- [`spatial_car_proper()`](https://gillescolling.com/tulpa/reference/spatial_car_proper.md)
  : Proper CAR spatial structure
- [`tulpa_car_precision_Q()`](https://gillescolling.com/tulpa/reference/tulpa_car_precision_Q.md)
  : CAR precision matrix of an adjacency graph
- [`spatial_bym2()`](https://gillescolling.com/tulpa/reference/spatial_bym2.md)
  : BYM2 spatial structure
- [`spatial_gp()`](https://gillescolling.com/tulpa/reference/spatial_gp.md)
  [`print(`*`<tulpa_gp>`*`)`](https://gillescolling.com/tulpa/reference/spatial_gp.md)
  [`print(`*`<tulpa_hsgp>`*`)`](https://gillescolling.com/tulpa/reference/spatial_gp.md)
  : Gaussian process spatial structure (NNGP)
- [`validate_gp()`](https://gillescolling.com/tulpa/reference/validate_gp.md)
  : Validate a GP spatial specification against data
- [`spatial_multiscale()`](https://gillescolling.com/tulpa/reference/spatial_multiscale.md)
  [`print(`*`<tulpa_multiscale>`*`)`](https://gillescolling.com/tulpa/reference/spatial_multiscale.md)
  : Multi-scale Gaussian process spatial structure
- [`spatial_svc()`](https://gillescolling.com/tulpa/reference/spatial_svc.md)
  [`print(`*`<tulpa_svc>`*`)`](https://gillescolling.com/tulpa/reference/spatial_svc.md)
  : Spatially varying coefficient structure
- [`spatial_rsr()`](https://gillescolling.com/tulpa/reference/spatial_rsr.md)
  [`print(`*`<tulpa_rsr>`*`)`](https://gillescolling.com/tulpa/reference/spatial_rsr.md)
  : Restricted spatial regression (RSR)
- [`spatial_spde()`](https://gillescolling.com/tulpa/reference/spatial_spde.md)
  : SPDE spatial field (Matern via triangular mesh)
- [`spatial_spde_custom()`](https://gillescolling.com/tulpa/reference/spatial_spde_custom.md)
  : SPDE spatial field from custom matrices
- [`tulpa_spde_precision_Q()`](https://gillescolling.com/tulpa/reference/tulpa_spde_precision_Q.md)
  : Rebuild the SPDE/Matern field precision matrix
- [`tulpa_spde_log_hyperprior()`](https://gillescolling.com/tulpa/reference/tulpa_spde_log_hyperprior.md)
  : SPDE field hyperprior log density on (range, sigma)
- [`temporal_rw1()`](https://gillescolling.com/tulpa/reference/temporal_rw1.md)
  : RW1 temporal structure (first-order random walk)
- [`temporal_rw2()`](https://gillescolling.com/tulpa/reference/temporal_rw2.md)
  : RW2 temporal structure (second-order random walk)
- [`temporal_ar1()`](https://gillescolling.com/tulpa/reference/temporal_ar1.md)
  : AR1 temporal structure (first-order autoregressive)
- [`temporal_ar2()`](https://gillescolling.com/tulpa/reference/temporal_ar2.md)
  : AR(2) temporal latent field (second-order autoregressive)
- [`temporal_ar()`](https://gillescolling.com/tulpa/reference/temporal_ar.md)
  [`print(`*`<tulpa_temporal_latent_block>`*`)`](https://gillescolling.com/tulpa/reference/temporal_ar.md)
  : AR(p) temporal latent field (general-order autoregressive)
- [`temporal_gp()`](https://gillescolling.com/tulpa/reference/temporal_gp.md)
  [`print(`*`<tulpa_temporal_gp>`*`)`](https://gillescolling.com/tulpa/reference/temporal_gp.md)
  : Gaussian process temporal structure
- [`temporal_multiscale()`](https://gillescolling.com/tulpa/reference/temporal_multiscale.md)
  [`print(`*`<tulpa_temporal_multiscale>`*`)`](https://gillescolling.com/tulpa/reference/temporal_multiscale.md)
  : Multi-scale temporal structure
- [`validate_temporal_multiscale()`](https://gillescolling.com/tulpa/reference/validate_temporal_multiscale.md)
  : Validate a multi-scale temporal specification against data
- [`temporal_tvc()`](https://gillescolling.com/tulpa/reference/temporal_tvc.md)
  [`print(`*`<tulpa_tvc>`*`)`](https://gillescolling.com/tulpa/reference/temporal_tvc.md)
  : Time-varying coefficient structure
- [`temporal_rtr()`](https://gillescolling.com/tulpa/reference/temporal_rtr.md)
  [`print(`*`<tulpa_rtr>`*`)`](https://gillescolling.com/tulpa/reference/temporal_rtr.md)
  : Restricted temporal regression (RTR)
- [`spatiotemporal()`](https://gillescolling.com/tulpa/reference/spatiotemporal.md)
  : Spatiotemporal interaction specification
- [`spatiotemporal_gp()`](https://gillescolling.com/tulpa/reference/spatiotemporal_gp.md)
  : Non-separable spatiotemporal GP
- [`svc()`](https://gillescolling.com/tulpa/reference/svc.md)
  [`summary(`*`<tulpa_svc_posterior>`*`)`](https://gillescolling.com/tulpa/reference/svc.md)
  [`print(`*`<tulpa_svc_posterior>`*`)`](https://gillescolling.com/tulpa/reference/svc.md)
  [`print(`*`<tulpa_svc_summary>`*`)`](https://gillescolling.com/tulpa/reference/svc.md)
  : Extract spatially-varying coefficients from a fitted model
- [`tvc()`](https://gillescolling.com/tulpa/reference/tvc.md)
  [`print(`*`<tulpa_tvc_posterior>`*`)`](https://gillescolling.com/tulpa/reference/tvc.md)
  [`print(`*`<tulpa_tvc_summary>`*`)`](https://gillescolling.com/tulpa/reference/tvc.md)
  [`summary(`*`<tulpa_tvc_posterior>`*`)`](https://gillescolling.com/tulpa/reference/tvc.md)
  : Extract temporally-varying coefficients from a fitted model
- [`latent()`](https://gillescolling.com/tulpa/reference/latent.md) :
  Mark an expression as a latent block in a tulpa formula
- [`latent_factor()`](https://gillescolling.com/tulpa/reference/latent_factor.md)
  [`print(`*`<tulpa_latent>`*`)`](https://gillescolling.com/tulpa/reference/latent_factor.md)
  : Create a latent factor specification
- [`adjacency()`](https://gillescolling.com/tulpa/reference/adjacency.md)
  [`print(`*`<tulpa_adjacency>`*`)`](https://gillescolling.com/tulpa/reference/adjacency.md)
  : Construct a spatial adjacency graph for areal models
- [`check_adjacency()`](https://gillescolling.com/tulpa/reference/check_adjacency.md)
  [`print(`*`<tulpa_adjacency_check>`*`)`](https://gillescolling.com/tulpa/reference/check_adjacency.md)
  : Validate a spatial adjacency matrix
- [`node_index()`](https://gillescolling.com/tulpa/reference/node_index.md)
  : Map cell identifiers to graph node indices
- [`compute_nngp_neighbors()`](https://gillescolling.com/tulpa/reference/compute_nngp_neighbors.md)
  : Compute nearest neighbors for NNGP
- [`tulpa_bar_field_specs()`](https://gillescolling.com/tulpa/reference/tulpa_bar_field_specs.md)
  : Expand a varying-coefficient bar into per-column field specs
- [`tulpa_bar_field_replicate()`](https://gillescolling.com/tulpa/reference/tulpa_bar_field_replicate.md)
  : Replicate an areal graph across the levels of a factor (replicated
  CAR)
- [`tulpa_is_spatial_bar()`](https://gillescolling.com/tulpa/reference/tulpa_is_spatial_bar.md)
  : Recognize an inline varying-coefficient bar

## Priors

The prior surface and the individual prior builders.

- [`tulpa_priors()`](https://gillescolling.com/tulpa/reference/tulpa_priors.md)
  [`print(`*`<tulpa_priors>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_priors.md)
  [`print(`*`<tulpa_prior>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_priors.md)
  [`format(`*`<tulpa_prior_normal>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_priors.md)
  [`format(`*`<tulpa_prior_half_normal>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_priors.md)
  [`format(`*`<tulpa_prior_half_cauchy>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_priors.md)
  [`format(`*`<tulpa_prior_gamma>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_priors.md)
  [`format(`*`<tulpa_prior_exponential>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_priors.md)
  [`format(`*`<tulpa_prior_beta>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_priors.md)
  [`format(`*`<tulpa_prior_pc>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_priors.md)
  [`format(`*`<tulpa_prior>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_priors.md)
  : Prior specification for tulpa models

- [`priors_default()`](https://gillescolling.com/tulpa/reference/priors_default.md)
  : Show default priors for a tulpa family

- [`prior_from_spec()`](https://gillescolling.com/tulpa/reference/prior_from_spec.md)
  :

  Build a `prior` list for
  [`tulpa_nested_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md)
  from a tulpa spec object

- [`prior_normal()`](https://gillescolling.com/tulpa/reference/prior_distributions.md)
  [`prior_half_normal()`](https://gillescolling.com/tulpa/reference/prior_distributions.md)
  [`prior_half_cauchy()`](https://gillescolling.com/tulpa/reference/prior_distributions.md)
  [`prior_gamma()`](https://gillescolling.com/tulpa/reference/prior_distributions.md)
  [`prior_exponential()`](https://gillescolling.com/tulpa/reference/prior_distributions.md)
  [`prior_beta()`](https://gillescolling.com/tulpa/reference/prior_distributions.md)
  [`prior_pc()`](https://gillescolling.com/tulpa/reference/prior_distributions.md)
  : Prior distributions

- [`re_cov_pc_lkj_prior()`](https://gillescolling.com/tulpa/reference/re_cov_pc_lkj_prior.md)
  : PC + LKJ hyperprior for a random-effect covariance

## Methods, criteria, and prediction

- [`tulpa_criteria()`](https://gillescolling.com/tulpa/reference/tulpa_criteria.md)
  [`print(`*`<tulpa_criteria>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_criteria.md)
  : Model criteria from a pointwise log-likelihood
- [`pointwise_loglik()`](https://gillescolling.com/tulpa/reference/criteria_doors.md)
  [`dic()`](https://gillescolling.com/tulpa/reference/criteria_doors.md)
  [`cpo()`](https://gillescolling.com/tulpa/reference/criteria_doors.md)
  [`waic(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/criteria_doors.md)
  [`loo(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/criteria_doors.md)
  : DIC, CPO, WAIC and PSIS-LOO on a fit
- [`wbic()`](https://gillescolling.com/tulpa/reference/wbic.md)
  [`print(`*`<tulpa_wbic>`*`)`](https://gillescolling.com/tulpa/reference/wbic.md)
  : Widely applicable Bayesian information criterion (WBIC)
- [`tulpa_kfold()`](https://gillescolling.com/tulpa/reference/tulpa_kfold.md)
  : K-fold cross-validation for a tulpa fit
- [`tulpa_reloo()`](https://gillescolling.com/tulpa/reference/tulpa_reloo.md)
  : Selective refit of high-Pareto-k observations (reloo)
- [`tulpa_psis()`](https://gillescolling.com/tulpa/reference/tulpa_psis.md)
  : Pareto-smoothed importance sampling
- [`tulpa_loglik()`](https://gillescolling.com/tulpa/reference/tulpa_loglik.md)
  : Streaming pointwise log-likelihood
- [`bayes_R2()`](https://gillescolling.com/tulpa/reference/bayes_R2.md)
  : Bayesian R-squared
- [`tulpa_powerscale_sensitivity()`](https://gillescolling.com/tulpa/reference/tulpa_powerscale_sensitivity.md)
  : Power-scaling prior / likelihood sensitivity
- [`compare_models()`](https://gillescolling.com/tulpa/reference/compare_models.md)
  : Compare models by information criteria
- [`model_average()`](https://gillescolling.com/tulpa/reference/model_average.md)
  : Model-averaged predictions
- [`predict(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/predict.tulpa_fit.md)
  : Predict at new covariate values
- [`fitted(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/fitted.tulpa_fit.md)
  : Fitted values
- [`residuals(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/residuals.tulpa_fit.md)
  : Residuals from a tulpa fit
- [`simulate(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/simulate.tulpa_fit.md)
  : Simulate responses from a fitted tulpa model
- [`fitted(`*`<tulpa_categorical>`*`)`](https://gillescolling.com/tulpa/reference/categorical_accessors.md)
  [`residuals(`*`<tulpa_categorical>`*`)`](https://gillescolling.com/tulpa/reference/categorical_accessors.md)
  [`predict(`*`<tulpa_categorical>`*`)`](https://gillescolling.com/tulpa/reference/categorical_accessors.md)
  [`posterior_predict(`*`<tulpa_categorical>`*`)`](https://gillescolling.com/tulpa/reference/categorical_accessors.md)
  [`pp_check(`*`<tulpa_categorical>`*`)`](https://gillescolling.com/tulpa/reference/categorical_accessors.md)
  : Observation-level accessors for categorical fits
- [`logLik(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/logLik.tulpa_fit.md)
  : The fit's log-scale goodness quantity
- [`AIC(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/AIC.tulpa_fit.md)
  [`BIC(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/AIC.tulpa_fit.md)
  : Information criteria on a tulpa fit
- [`posterior_linpred()`](https://gillescolling.com/tulpa/reference/posterior_linpred.md)
  : Posterior of the linear predictor
- [`latent_effects()`](https://gillescolling.com/tulpa/reference/latent_effects.md)
  : Latent block effects per coordinate
- [`posterior_predict()`](https://gillescolling.com/tulpa/reference/posterior_predict.md)
  : Posterior predictive replicates
- [`pp_check()`](https://gillescolling.com/tulpa/reference/pp_check.md)
  : Posterior predictive check
- [`prior_predict()`](https://gillescolling.com/tulpa/reference/prior_predict.md)
  [`print(`*`<tulpa_prior_predict>`*`)`](https://gillescolling.com/tulpa/reference/prior_predict.md)
  : Prior predictive simulation
- [`reexports`](https://gillescolling.com/tulpa/reference/reexports.md)
  [`tidy`](https://gillescolling.com/tulpa/reference/reexports.md)
  [`glance`](https://gillescolling.com/tulpa/reference/reexports.md) :
  Objects exported from other packages

## Reading a fit

Accessors for a fitted model: the coefficient surface, the posterior
draws in whatever representation the backend produced, and the extracted
latent effects.

- [`print(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/summary.tulpa_fit.md)
  [`summary(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/summary.tulpa_fit.md)
  [`coef(`*`<summary.tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/summary.tulpa_fit.md)
  [`print(`*`<summary.tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/summary.tulpa_fit.md)
  : Summarize and print a tulpa fit
- [`coef(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/coef.tulpa_fit.md)
  : Fixed-effect coefficients
- [`confint(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/confint.tulpa_fit.md)
  : Credible intervals for the fixed effects
- [`vcov(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/vcov.tulpa_fit.md)
  : Variance-covariance matrix of the fixed effects
- [`nobs(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/nobs.tulpa_fit.md)
  : Number of observations in a tulpa fit
- [`tidy(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/tidy.tulpa_fit.md)
  : Tidy fixed-effect table (broom-compatible)
- [`glance(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/glance.tulpa_fit.md)
  : Model-level summary statistics (broom-compatible)
- [`tulpa_fit_summary()`](https://gillescolling.com/tulpa/reference/tulpa_fit_summary.md)
  : Build the summary of a tulpa fit around a coefficient table
- [`fixef()`](https://gillescolling.com/tulpa/reference/fixef.md) :
  Fixed-effect coefficients (lme4-compatible)
- [`ranef()`](https://gillescolling.com/tulpa/reference/ranef.md) :
  Random-effect summaries
- [`VarCorr()`](https://gillescolling.com/tulpa/reference/VarCorr.md) :
  Random-effect variances and correlations
- [`posterior_sample()`](https://gillescolling.com/tulpa/reference/posterior_sample.md)
  : Posterior parameter sample from a fit
- [`mcmc_draws()`](https://gillescolling.com/tulpa/reference/mcmc_draws.md)
  : MCMC chain draws from a fit
- [`tulpa_posterior_draws()`](https://gillescolling.com/tulpa/reference/tulpa_posterior_draws.md)
  : Posterior draws from a nested-Laplace fit
- [`tulpa_outer_grid()`](https://gillescolling.com/tulpa/reference/tulpa_outer_grid.md)
  : The outer hyperparameter grid of a nested-Laplace fit
- [`tulpa_hyper_draws()`](https://gillescolling.com/tulpa/reference/tulpa_hyper_draws.md)
  : Hyperparameter draws from a nested-Laplace fit
- [`tulpa_draws_array()`](https://gillescolling.com/tulpa/reference/tulpa_draws_array.md)
  : Posterior draws as a 3D array
- [`as_draws()`](https://gillescolling.com/tulpa/reference/as_draws.md)
  [`as_draws_array()`](https://gillescolling.com/tulpa/reference/as_draws.md)
  [`as_draws_matrix()`](https://gillescolling.com/tulpa/reference/as_draws.md)
  [`as_draws_df()`](https://gillescolling.com/tulpa/reference/as_draws.md)
  [`as_draws_rvars()`](https://gillescolling.com/tulpa/reference/as_draws.md)
  : Posterior draws in the posterior package's format
- [`print(`*`<tulpa_temporal_field_fit>`*`)`](https://gillescolling.com/tulpa/reference/temporal.md)
  [`print(`*`<tulpa_temporal_field>`*`)`](https://gillescolling.com/tulpa/reference/temporal.md)
  [`temporal()`](https://gillescolling.com/tulpa/reference/temporal.md)
  [`print(`*`<tulpa_temporal_posterior>`*`)`](https://gillescolling.com/tulpa/reference/temporal.md)
  [`summary(`*`<tulpa_temporal_posterior>`*`)`](https://gillescolling.com/tulpa/reference/temporal.md)
  [`print(`*`<tulpa_temporal_summary>`*`)`](https://gillescolling.com/tulpa/reference/temporal.md)
  : Extract temporal effects from a fitted model
- [`spatiotemporal_effects()`](https://gillescolling.com/tulpa/reference/spatiotemporal_effects.md)
  [`print(`*`<tulpa_st_summary>`*`)`](https://gillescolling.com/tulpa/reference/spatiotemporal_effects.md)
  : Extract spatiotemporal effects from fitted model
- [`smooth_effects()`](https://gillescolling.com/tulpa/reference/smooth_effects.md)
  : Extract fitted covariate smooths
- [`field_effects()`](https://gillescolling.com/tulpa/reference/field_effects.md)
  : Spatial field effects per unit
- [`latent_factors()`](https://gillescolling.com/tulpa/reference/latent_factors.md)
  : Extract latent factor posteriors from fit

## Diagnostics

Convergence for sampled fits, approximation reliability for
deterministic ones, and the residual / goodness-of-fit surface both
share.

- [`diagnostics()`](https://gillescolling.com/tulpa/reference/diagnostics.md)
  [`print(`*`<laplace_diagnostics>`*`)`](https://gillescolling.com/tulpa/reference/diagnostics.md)
  : Posterior diagnostics for a fitted model
- [`check_diagnostics()`](https://gillescolling.com/tulpa/reference/check_diagnostics.md)
  : Quick convergence check
- [`diagnostic_summary()`](https://gillescolling.com/tulpa/reference/diagnostic_summary.md)
  [`print(`*`<tulpa_diagnostic_summary>`*`)`](https://gillescolling.com/tulpa/reference/diagnostic_summary.md)
  : Comprehensive diagnostic summary
- [`energy_bfmi()`](https://gillescolling.com/tulpa/reference/energy_bfmi.md)
  : Energy Bayesian Fraction of Missing Information (E-BFMI)
- [`select_main_params()`](https://gillescolling.com/tulpa/reference/select_main_params.md)
  : Select the "main" model parameters for diagnostic display
- [`n_divergent()`](https://gillescolling.com/tulpa/reference/n_divergent.md)
  : Number of divergent transitions
- [`geweke_test()`](https://gillescolling.com/tulpa/reference/geweke_test.md)
  [`print(`*`<tulpa_geweke>`*`)`](https://gillescolling.com/tulpa/reference/geweke_test.md)
  : Geweke convergence test
- [`moran_i()`](https://gillescolling.com/tulpa/reference/moran_i.md) :
  Moran's I test for spatial autocorrelation in residuals
- [`durbin_watson()`](https://gillescolling.com/tulpa/reference/durbin_watson.md)
  : Durbin-Watson test for temporal autocorrelation
- [`tulpa_variogram()`](https://gillescolling.com/tulpa/reference/tulpa_variogram.md)
  [`plot(`*`<tulpa_variogram>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_variogram.md)
  [`print(`*`<tulpa_variogram>`*`)`](https://gillescolling.com/tulpa/reference/tulpa_variogram.md)
  : Empirical semivariogram of residuals
- [`pit_residuals()`](https://gillescolling.com/tulpa/reference/pit_residuals.md)
  : PIT (probability integral transform) residuals
- [`tulpa_pit()`](https://gillescolling.com/tulpa/reference/tulpa_pit.md)
  : Probability integral transform from a predictive CDF
- [`test_uniformity()`](https://gillescolling.com/tulpa/reference/simulation_tests.md)
  [`test_dispersion()`](https://gillescolling.com/tulpa/reference/simulation_tests.md)
  [`test_outliers()`](https://gillescolling.com/tulpa/reference/simulation_tests.md)
  [`test_zero_inflation()`](https://gillescolling.com/tulpa/reference/simulation_tests.md)
  : Simulation-based residual tests
- [`check_model()`](https://gillescolling.com/tulpa/reference/check_model.md)
  : Diagnostic panel plot
- [`spatial_range()`](https://gillescolling.com/tulpa/reference/spatial_range.md)
  : Extract spatial range and variance from a fitted spatial model
- [`temporal_corr()`](https://gillescolling.com/tulpa/reference/temporal_corr.md)
  : Extract temporal correlation parameters from a fitted model
- [`post_hoc_lm()`](https://gillescolling.com/tulpa/reference/post_hoc_lm.md)
  [`print(`*`<post_hoc_lm>`*`)`](https://gillescolling.com/tulpa/reference/post_hoc_lm.md)
  : Fit a post-hoc linear model on estimated parameters

## Calibration

Simulation-based calibration. Where the diagnostics above score one fit,
these score whether an inference algorithm’s posteriors are calibrated
across the generative model, by reading the whole marginal CDF.

- [`sbc()`](https://gillescolling.com/tulpa/reference/sbc.md)
  [`print(`*`<tulpa_sbc>`*`)`](https://gillescolling.com/tulpa/reference/sbc.md)
  [`summary(`*`<tulpa_sbc>`*`)`](https://gillescolling.com/tulpa/reference/sbc.md)
  [`print(`*`<tulpa_sbc_summary>`*`)`](https://gillescolling.com/tulpa/reference/sbc.md)
  [`plot(`*`<tulpa_sbc>`*`)`](https://gillescolling.com/tulpa/reference/sbc.md)
  : Simulation-based calibration
- [`sbc_mixture()`](https://gillescolling.com/tulpa/reference/sbc_predictive.md)
  [`sbc_normal()`](https://gillescolling.com/tulpa/reference/sbc_predictive.md)
  [`sbc_discrete()`](https://gillescolling.com/tulpa/reference/sbc_predictive.md)
  [`sbc_rank()`](https://gillescolling.com/tulpa/reference/sbc_predictive.md)
  [`sbc_draws()`](https://gillescolling.com/tulpa/reference/sbc_predictive.md)
  : Predictive shapes an SBC fitter reports

## Plots

- [`plot_rhat()`](https://gillescolling.com/tulpa/reference/mcmc_plots.md)
  [`plot_ess()`](https://gillescolling.com/tulpa/reference/mcmc_plots.md)
  [`plot_acf()`](https://gillescolling.com/tulpa/reference/mcmc_plots.md)
  [`plot_pairs()`](https://gillescolling.com/tulpa/reference/mcmc_plots.md)
  [`plot_divergences()`](https://gillescolling.com/tulpa/reference/mcmc_plots.md)
  [`plot_energy()`](https://gillescolling.com/tulpa/reference/mcmc_plots.md)
  : MCMC diagnostic plots
- [`plot(`*`<tulpa_fit>`*`)`](https://gillescolling.com/tulpa/reference/plot.tulpa_fit.md)
  : Plot fixed-effect posteriors
- [`plot_diagnostics()`](https://gillescolling.com/tulpa/reference/plot_diagnostics.md)
  : Multi-Panel Diagnostic Figure
- [`plot_map()`](https://gillescolling.com/tulpa/reference/plot_map.md)
  : Plot spatial predictions as a map
- [`plot_map_panel()`](https://gillescolling.com/tulpa/reference/plot_map_panel.md)
  : Plot multiple maps in a grid

## Outer-grid integration and utilities

The node designs the outer hyperparameter integration is laid on, the
axis-provenance surface, and the small numerical helpers.

- [`ccd_grid()`](https://gillescolling.com/tulpa/reference/ccd_grid.md)
  [`ccd_to_theta()`](https://gillescolling.com/tulpa/reference/ccd_grid.md)
  [`ccd_weights()`](https://gillescolling.com/tulpa/reference/ccd_grid.md)
  : Central composite design (CCD) grid for nested-Laplace integration

- [`tulpa_ccd_outer_grid()`](https://gillescolling.com/tulpa/reference/tulpa_ccd_outer_grid.md)
  : Mode-centred central composite design over outer hyperparameters

- [`hyper_axis_spec()`](https://gillescolling.com/tulpa/reference/hyper_axis_spec.md)
  [`print(`*`<tulpa_hyper_axis_spec>`*`)`](https://gillescolling.com/tulpa/reference/hyper_axis_spec.md)
  : Describe one outer-grid hyperparameter axis

- [`auto_grid()`](https://gillescolling.com/tulpa/reference/auto_grid.md)
  : Mark an outer-grid setting as a default rather than a pin

- [`auto_grid_place()`](https://gillescolling.com/tulpa/reference/auto_grid_place.md)
  : May the placement pass move a marked outer-grid axis?

- [`is_auto_grid()`](https://gillescolling.com/tulpa/reference/is_auto_grid.md)
  : Is an outer-grid setting marked as a default?

- [`tulpa_grid_axis()`](https://gillescolling.com/tulpa/reference/tulpa_grid_axis.md)
  : Read a default nested-Laplace outer-grid axis

- [`tulpa_grid_log_quad()`](https://gillescolling.com/tulpa/reference/tulpa_grid_log_quad.md)
  : Per-cell log quadrature weight of an outer grid

- [`tulpa_theta_matrix()`](https://gillescolling.com/tulpa/reference/tulpa_theta_matrix.md)
  : A fit's outer grid as a named matrix

- [`tulpa_normalise_weights_safe()`](https://gillescolling.com/tulpa/reference/tulpa_normalise_weights_safe.md)
  : Normalise outer-grid log-marginals to posterior cell weights

- [`rubins_pool()`](https://gillescolling.com/tulpa/reference/rubins_pool.md)
  : Pool multiple imputation draws via Rubin's rules

- [`sn_match()`](https://gillescolling.com/tulpa/reference/skew_normal.md)
  [`sn_cdf()`](https://gillescolling.com/tulpa/reference/skew_normal.md)
  [`sn_quantile()`](https://gillescolling.com/tulpa/reference/skew_normal.md)
  : Skew-normal distribution matched to three cumulants

- [`tulpa_profile()`](https://gillescolling.com/tulpa/reference/tulpa_profile.md)
  : Profile a fit by solver phase

- [`tulpa_check_control()`](https://gillescolling.com/tulpa/reference/tulpa_check_control.md)
  :

  Validate a `control = list()` surface against its canonical key set

## Helpers for model packages

- [`tulpa_joint_axis_specs_from_grid()`](https://gillescolling.com/tulpa/reference/tulpa_joint_axis_specs_from_grid.md)
  : Rebuild axis specs from an already-assembled outer grid
- [`tulpa_joint_grid_batch()`](https://gillescolling.com/tulpa/reference/tulpa_joint_grid_batch.md)
  : Fit multiple joint nested-Laplace models through one fused grid
  solve
- [`tulpa_batched_pareto_k()`](https://gillescolling.com/tulpa/reference/tulpa_batched_pareto_k.md)
  : Outer Pareto-k-hat for a batched-target grid-integrated fit
- [`tulpa_joint_inner_vcov_blocks()`](https://gillescolling.com/tulpa/reference/tulpa_joint_inner_vcov_blocks.md)
  : Per-cell constrained inverse-precision sub-block for a joint fit
- [`tulpa_joint_inner_vcov_mixture()`](https://gillescolling.com/tulpa/reference/tulpa_joint_inner_vcov_mixture.md)
  : Outer-grid posterior covariance of a joint fit's latent coordinates
- [`tulpa_hyper_grid_supports()`](https://gillescolling.com/tulpa/reference/tulpa_hyper_grid_supports.md)
  : Per-axis integrated support of an outer grid
- [`tulpa_hyper_slice_home()`](https://gillescolling.com/tulpa/reference/tulpa_hyper_slice_home.md)
  : Per-cell refinement tag of an outer grid
- [`tulpa_hyper_copy_slab_density()`](https://gillescolling.com/tulpa/reference/tulpa_hyper_copy_slab_density.md)
  [`tulpa_hyper_check_copy_slab()`](https://gillescolling.com/tulpa/reference/tulpa_hyper_copy_slab_density.md)
  : The copy-scale axis's slab measure
- [`tulpa_iter_progress()`](https://gillescolling.com/tulpa/reference/tulpa_iter_progress.md)
  : Progress reporter for a counted R-side fitting loop
