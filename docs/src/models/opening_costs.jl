# A machine can only be used once opened, at a fixed cost; a task weighs the
# same on every machine.
function opening_costs_model(data)
    machines = eachindex(data.capacity)
    tasks = eachindex(data.weight)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[k in machines, t in tasks], Bin)
    @variable(model, y[k in machines], Bin)    # machine k is open
    @constraint(model, assign[t in tasks], sum(x[k, t] for k in machines) == 1)
    @constraint(model, knapsack[k in machines],
        sum(data.weight[t] * x[k, t] for t in tasks) <= data.capacity[k] * y[k])
    @objective(model, Min,
        sum(data.cost[t, k] * x[k, t] for k in machines, t in tasks) +
        sum(data.opening_cost[k] * y[k] for k in machines))
    return model
end
