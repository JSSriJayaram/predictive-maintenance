-- Modes can overlap and need not exactly match the aggregate label.
SELECT SUM("TWF") AS tool_wear, SUM("HDF") AS heat_dissipation,
       SUM("PWF") AS power, SUM("OSF") AS overstrain, SUM("RNF") AS random
FROM readings;
