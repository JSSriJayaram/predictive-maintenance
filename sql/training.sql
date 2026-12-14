-- IDs are retained only for split auditing, never model inputs.
-- Failure-mode flags are excluded because they reveal the target.
SELECT "UDI", "Type", "Air temperature [K]", "Process temperature [K]",
       "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", "Machine failure"
FROM readings ORDER BY "UDI";
