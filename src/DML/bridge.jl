# Copyright (c) 2025 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

"""
    dantzig_wolfe_decomposition(model, dw_annotation; optimizer=nothing)

Decompose a JuMP `model` into a Dantzig-Wolfe reformulation using
the annotation function `dw_annotation`.

Returns `(decomp::DWReformulation, sp_id_map::Dict)` where `sp_id_map`
maps user-provided subproblem identifiers to `PricingSubproblemId`.

The master and every subproblem get their own instance of `optimizer`, or
of the optimizer attached to `model` when `optimizer` is `nothing`, and are
made silent. With HiGHS, they also get the parameters set on `model` (time
limit, threads, raw solver parameters), each applying to a single solve. With
another solver, or an explicit `optimizer`, these are not carried over.

To give every model the same parameters, pass them with the optimizer:

```julia
opt = optimizer_with_attributes(HiGHS.Optimizer, "threads" => 1)
decomp, sp_map = dantzig_wolfe_decomposition(model, ann; optimizer=opt)
```

To set a parameter on one model, call `MOI.set` on `master_model(decomp)`
or on a model in `sp_models(decomp)`:

```julia
MOI.set(master_model(decomp), MOI.Silent(), false)
for (_, sp) in sp_models(decomp)
    MOI.set(sp, MOI.TimeLimitSec(), 10.0)
end
```

# Example
```jldoctest
using JuMP, HiGHS, Vertigo

model = Model()
@variable(model, x[1:2, 1:3], Bin)
@constraint(model, assign[j in 1:3], sum(x[m,j] for m in 1:2) >= 1)
@constraint(model, cap[m in 1:2], sum(x[m,j] for j in 1:3) <= 2)
@objective(model, Min, sum(x))

decomp, sp_map = @dantzig_wolfe model begin
    x[m, _] => subproblem(m)
    assign[_] => master()
    cap[m] => subproblem(m)
end

length(collect(subproblem_ids(decomp)))

# output

2
```
"""
function dantzig_wolfe_decomposition(
    model::JuMP.Model, dw_annotation;
    optimizer=nothing
)
    master_vars = _master_variables(model, dw_annotation)
    sp_vars_partition = _partition_subproblem_variables(
        model, dw_annotation
    )
    master_constrs = _master_constraints(model, dw_annotation)
    sp_constrs_partition = _partition_subproblem_constraints(
        model, dw_annotation
    )
    _check_all_constraints_assigned(
        model, master_constrs, sp_constrs_partition
    )

    # Create master JuMP model
    master_model = JuMP.Model()
    JuMP.set_objective_sense(
        master_model, JuMP.objective_sense(model)
    )

    var_mapping = VariableMapping()
    constr_mapping = ConstraintMapping()

    # Register master variables
    master_var_infos = Dict(
        var_name => Dict(
            idx => _original_var_info(model, var_name, idx)
            for idx in indexes
        )
        for (var_name, indexes) in master_vars
    )
    _register_variables!(
        master_model, var_mapping, model, master_var_infos
    )

    # Create subproblem JuMP models
    user_sp_ids = collect(keys(sp_vars_partition))
    sp_jump_models = Dict(
        sp_id => JuMP.Model() for sp_id in user_sp_ids
    )

    # Register subproblem variables
    sp_var_infos = Dict(
        sp_id => Dict(
            var_name => Dict(
                idx => _original_var_info(model, var_name, idx)
                for idx in indexes
            )
            for (var_name, indexes) in var_by_names
        )
        for (sp_id, var_by_names) in sp_vars_partition
    )

    for (sp_id, var_infos_by_names) in sp_var_infos
        _register_variables!(
            sp_jump_models[sp_id], var_mapping,
            model, var_infos_by_names
        )
    end

    # Register subproblem constraints
    _check_subproblem_constraints(
        model, sp_constrs_partition, sp_jump_models, master_model,
        var_mapping
    )
    for (sp_id, constr_by_names) in sp_constrs_partition
        _register_constraints!(
            sp_jump_models[sp_id], constr_mapping,
            model, constr_by_names, var_mapping
        )
    end

    # Register master (coupling) constraints
    _register_constraints!(
        master_model, constr_mapping,
        model, master_constrs, var_mapping
    )

    # Register objectives
    for sp_id in user_sp_ids
        _register_objective!(
            sp_jump_models[sp_id], model, var_mapping;
            is_master=false
        )
    end
    _register_objective!(
        master_model, model, var_mapping; is_master=true
    )

    # Resolve optimizer: explicit kwarg > original model's optimizer
    opt = optimizer
    if opt === nothing
        opt = _get_optimizer(model)
    end

    for reform_model in (master_model, values(sp_jump_models)...)
        if opt !== nothing
            JuMP.set_optimizer(reform_model, opt)
        end
        JuMP.set_silent(reform_model)
    end

    # Deterministic sp_id mapping
    sorted_ids = sort(collect(user_sp_ids))
    sp_id_map = Dict(
        id => PricingSubproblemId(i)
        for (i, id) in enumerate(sorted_ids)
    )

    # Build DWReformulation via builder
    sense = JuMP.objective_sense(model)
    minimize = (sense == MOI.MIN_SENSE)
    builder = DWReformulationBuilder{JuMP.VariableRef}(
        minimize=minimize
    )

    for id in sorted_ids
        lm, um = _multiplicity(id)
        add_subproblem!(builder, sp_id_map[id], 0.0, lm, um)
    end

    # Collect original objective coefficients
    orig_obj = JuMP.objective_function(model)
    orig_costs = _extract_costs(orig_obj)

    # Register subproblem variables and coupling coefficients
    for (user_id, var_by_names) in sp_vars_partition
        sp_id = sp_id_map[user_id]
        sp_model = sp_jump_models[user_id]
        for (var_name, indexes) in var_by_names
            for idx in sort(collect(indexes))
                orig_var = get_scalar_object(model, var_name, idx)
                reform_var = var_mapping[orig_var]
                moi_idx = JuMP.index(reform_var)
                cost = get(orig_costs, orig_var, 0.0)
                is_int = JuMP.is_integer(reform_var) ||
                    JuMP.is_binary(reform_var)
                add_sp_variable!(builder, sp_id, moi_idx, cost, is_int)
                add_mapping!(builder, orig_var, sp_id, moi_idx)
            end
        end
    end

    # Register coupling constraints and coefficients
    _register_coupling_data!(
        builder, model, master_model, master_constrs,
        constr_mapping, var_mapping, sp_id_map,
        sp_vars_partition, sp_jump_models
    )

    # Register pure master variables
    _register_pure_master_data!(
        builder, model, master_model, master_vars,
        master_constrs, constr_mapping, var_mapping,
        orig_costs
    )

    # Add convexity constraints to master, before the build: a setup
    # variable has coupling coefficients in them.
    setup_vars = _setup_variables(model, dw_annotation)
    conv_ub_map = Dict{PricingSubproblemId,TaggedCI}()
    conv_lb_map = Dict{PricingSubproblemId,TaggedCI}()

    for id in sorted_ids
        sp_id = sp_id_map[id]
        lm, um = _multiplicity(id)
        conv_lb_ref = @JuMP.constraint(master_model, 0 >= lm)
        conv_ub_ref = @JuMP.constraint(master_model, 0 <= um)
        conv_lb_map[sp_id] = TaggedCI(JuMP.index(conv_lb_ref))
        conv_ub_map[sp_id] = TaggedCI(JuMP.index(conv_ub_ref))
        if haskey(setup_vars, id)
            setup_var = JuMP.index(var_mapping[setup_vars[id]])
            add_setup_variable!(
                builder, sp_id, setup_var,
                JuMP.index(conv_lb_ref), JuMP.index(conv_ub_ref)
            )
        end
    end

    decomp = build(builder)

    # Wire MOI backends
    sp_backends = Dict{PricingSubproblemId,Any}(
        sp_id_map[id] => JuMP.backend(sp_jump_models[id])
        for id in user_sp_ids
    )
    set_models!(
        decomp, JuMP.backend(master_model),
        sp_backends, conv_ub_map, conv_lb_map
    )
    decomp.original_fingerprint = _model_fingerprint(JuMP.backend(model))

    return (decomp, sp_id_map)
end

# A subproblem constraint is copied with the terms of its subproblem's
# variables only: a variable of another subproblem or of the master would
# silently drop out of it.
function _check_subproblem_constraints(
    model, sp_constrs_partition, sp_jump_models, master_model, var_mapping
)
    for (sp_id, constr_by_names) in sp_constrs_partition
        sp_model = get(sp_jump_models, sp_id, nothing)
        for (constr_name, indexes) in constr_by_names, idx in indexes
            constr = get_scalar_object(model, constr_name, idx)
            func = JuMP.constraint_object(constr).func
            for var in _variables(func)
                owner = JuMP.owner_model(var_mapping[var])
                if owner !== sp_model
                    location = _model_label(
                        owner, sp_jump_models, master_model
                    )
                    error(
                        "Constraint $(_object_label(constr_name, idx)) " *
                        "is assigned to subproblem $sp_id but contains " *
                        "$var, a variable of $location. A subproblem " *
                        "constraint can only contain variables of its " *
                        "subproblem: annotate it master()."
                    )
                end
            end
        end
    end
    return
end

_variables(func::JuMP.AffExpr) =
    (var for (var, coeff) in func.terms if !iszero(coeff))
_variables(var::JuMP.VariableRef) = (var,)

function _model_label(model, sp_jump_models, master_model)
    if model === master_model
        return "the master"
    end
    return "subproblem $(findfirst(m -> m === model, sp_jump_models))"
end

_object_label(name, ::Tuple{}) = string(name)
_object_label(name, idx) = string(name, "[", join(idx, ", "), "]")

function _get_optimizer(model::JuMP.Model)
    be = JuMP.backend(model)
    if be isa MOI.Utilities.CachingOptimizer
        opt = be.optimizer
        if opt !== nothing
            inner = _unwrap_optimizer(opt)
            inner !== nothing && return MOI.OptimizerWithAttributes(
                typeof(inner), _solver_parameters(inner)
            )
        end
    end
    return nothing
end

# MOI cannot list the raw parameters given to a solver: each solver needs its
# own method.
_solver_parameters(_optimizer) = Pair{MOI.AbstractOptimizerAttribute,Any}[]

function _solver_parameters(optimizer::HiGHS.Optimizer)
    return Pair{MOI.AbstractOptimizerAttribute,Any}[
        MOI.RawOptimizerAttribute(name) => value
        for (name, value) in optimizer.options
    ]
end

_unwrap_optimizer(opt) = opt
function _unwrap_optimizer(
    opt::MOI.Bridges.LazyBridgeOptimizer
)
    return opt.model
end

function _extract_costs(obj::JuMP.AffExpr)
    return Dict{JuMP.VariableRef,Float64}(
        var => coeff for (var, coeff) in obj.terms
    )
end

function _extract_costs(obj::JuMP.VariableRef)
    return Dict{JuMP.VariableRef,Float64}(obj => 1.0)
end

function _extract_costs(obj)
    return Dict{JuMP.VariableRef,Float64}()
end

function _register_coupling_data!(
    builder, model, master_model, master_constrs,
    constr_mapping, var_mapping, sp_id_map,
    sp_vars_partition, sp_jump_models
)
    # Build inverse: reform_var -> (user_sp_id, moi_idx)
    sp_var_lookup = Dict{JuMP.VariableRef,Tuple{Any,MOI.VariableIndex}}()
    for (user_id, var_by_names) in sp_vars_partition
        sp_model = sp_jump_models[user_id]
        for (var_name, indexes) in var_by_names
            for idx in indexes
                orig_var = get_scalar_object(model, var_name, idx)
                reform_var = var_mapping[orig_var]
                sp_var_lookup[reform_var] = (
                    user_id, JuMP.index(reform_var)
                )
            end
        end
    end

    for (constr_name, constr_indexes) in master_constrs
        for idx in sort(collect(constr_indexes))
            orig_constr = get_scalar_object(
                model, constr_name, idx
            )
            orig_constr_obj = JuMP.constraint_object(orig_constr)
            _check_master_set(orig_constr, orig_constr_obj.set)
            reform_constr = constr_mapping[orig_constr]
            cstr_moi = JuMP.index(reform_constr)
            rhs = JuMP.normalized_rhs(reform_constr)
            add_coupling_constraint!(builder, cstr_moi, rhs)

            # Extract coupling coefficients from original
            # constraint (uses original variables)
            _add_coupling_from_func!(
                builder, orig_constr_obj.func, cstr_moi,
                var_mapping, sp_var_lookup, sp_id_map
            )
        end
    end
end

# A master constraint has a single right-hand side.
_check_master_set(_, ::Union{MOI.EqualTo,MOI.LessThan,MOI.GreaterThan}) = nothing

function _check_master_set(constr, ::MOI.Interval)
    error(
        "Master constraint $constr has two bounds, which the master does " *
        "not support. Write it as two named constraints, one with `>=` " *
        "and one with `<=`."
    )
end

function _add_coupling_from_func!(
    builder, func::JuMP.AffExpr, cstr_moi,
    var_mapping, sp_var_lookup, sp_id_map
)
    for (orig_var, coeff) in func.terms
        reform_var = var_mapping[orig_var]
        if haskey(sp_var_lookup, reform_var)
            user_id, moi_idx = sp_var_lookup[reform_var]
            sp_id = sp_id_map[user_id]
            add_coupling_coefficient!(
                builder, sp_id, moi_idx, cstr_moi, coeff
            )
        end
    end
end

function _add_coupling_from_func!(
    builder, single_var::JuMP.VariableRef, cstr_moi,
    var_mapping, sp_var_lookup, sp_id_map
)
    reform_var = var_mapping[single_var]
    if haskey(sp_var_lookup, reform_var)
        user_id, moi_idx = sp_var_lookup[reform_var]
        sp_id = sp_id_map[user_id]
        add_coupling_coefficient!(
            builder, sp_id, moi_idx, cstr_moi, 1.0
        )
    end
end

function _register_pure_master_data!(
    builder, model, master_model, master_vars,
    master_constrs, constr_mapping, var_mapping,
    orig_costs
)
    isempty(master_vars) && return

    for (var_name, indexes) in master_vars
        for idx in sort(collect(indexes))
            orig_var = get_scalar_object(model, var_name, idx)
            reform_var = var_mapping[orig_var]
            moi_idx = JuMP.index(reform_var)

            cost = get(orig_costs, orig_var, 0.0)
            lb = JuMP.has_lower_bound(reform_var) ? JuMP.lower_bound(reform_var) : -Inf
            ub = JuMP.has_upper_bound(reform_var) ? JuMP.upper_bound(reform_var) : Inf
            is_int = JuMP.is_integer(reform_var) || JuMP.is_binary(reform_var)

            if JuMP.is_binary(reform_var)
                lb = 0.0
                ub = 1.0
            end
            # A fixing is neither a lower nor an upper bound for JuMP.
            if JuMP.is_fixed(reform_var)
                lb = ub = JuMP.fix_value(reform_var)
            end

            add_pure_master_variable!(
                builder, moi_idx, cost, lb, ub, is_int
            )
            add_pure_master_mapping!(builder, orig_var, moi_idx)

            # Find coupling constraints involving this variable
            for (constr_name, constr_indexes) in master_constrs
                for cidx in constr_indexes
                    orig_constr = get_scalar_object(
                        model, constr_name, cidx
                    )
                    orig_constr_obj = JuMP.constraint_object(
                        orig_constr
                    )
                    coeff = _get_coeff_in_func(
                        orig_constr_obj.func, orig_var
                    )
                    if !iszero(coeff)
                        reform_constr = constr_mapping[orig_constr]
                        cstr_moi = JuMP.index(reform_constr)
                        add_pure_master_coupling!(
                            builder, moi_idx, cstr_moi, coeff
                        )
                    end
                end
            end
        end
    end
end

function _get_coeff_in_func(func::JuMP.AffExpr, var)
    return get(func.terms, var, 0.0)
end

function _get_coeff_in_func(single_var::JuMP.VariableRef, var)
    return single_var == var ? 1.0 : 0.0
end

function _get_coeff_in_func(::Any, ::Any)
    return 0.0
end
