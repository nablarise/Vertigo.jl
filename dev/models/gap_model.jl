# Every task goes to exactly one machine, and the load of a machine stays
# within its capacity.
function gap_model(data)
    machines = axes(data.cost, 1)
    tasks = axes(data.cost, 2)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[k in machines, t in tasks], Bin)
    @constraint(model, assign[t in tasks], sum(x[k, t] for k in machines) == 1)
    @constraint(model, knapsack[k in machines],
        sum(data.weight[k, t] * x[k, t] for t in tasks) <= data.capacity[k])
    @objective(model, Min,
        sum(data.cost[k, t] * x[k, t] for k in machines, t in tasks))
    return model
end
