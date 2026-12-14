SELECT "Type", COUNT(*) AS samples, SUM("Machine failure") AS failures,
       ROUND(100.0 * AVG("Machine failure"), 3) AS failure_percent
FROM readings GROUP BY "Type" ORDER BY "Type";
