# Investigation workflow

Generated from the compiled LangGraph workflow in `graph/main.py`. Risk assessment waits for all seven domain checks. Damage and fraud wait for vehicle intelligence.

```mermaid
graph TD;
	__start__ --> run_customer;
	__start__ --> run_document;
	__start__ --> run_police;
	__start__ --> run_policy;
	__start__ --> run_vehicle;
	run_customer --> run_risk_assessment;
	run_damage --> run_risk_assessment;
	run_document --> run_risk_assessment;
	run_fraud --> run_risk_assessment;
	run_police --> run_risk_assessment;
	run_policy --> run_risk_assessment;
	run_recommendation --> run_communication;
	run_risk_assessment --> run_recommendation;
	run_vehicle --> run_damage;
	run_vehicle --> run_fraud;
	run_vehicle --> run_risk_assessment;
	run_communication --> __end__;
```

## Domain agent workflows

<details>
<summary>Vehicle</summary>

```mermaid
graph TD;
	__start__ --> initialize;
	agent -. &nbsp;END&nbsp; .-> parse_output;
	agent -. &nbsp;continue&nbsp; .-> tools;
	initialize --> agent;
	tools --> agent;
	parse_output --> __end__;
```

</details>

<details>
<summary>Policy</summary>

```mermaid
graph TD;
	__start__ --> initialize;
	agent -. &nbsp;END&nbsp; .-> parse_output;
	agent -. &nbsp;continue&nbsp; .-> tools;
	initialize --> agent;
	tools --> agent;
	parse_output --> __end__;
```

</details>

<details>
<summary>Customer history</summary>

```mermaid
graph TD;
	__start__ --> initialize;
	agent -. &nbsp;END&nbsp; .-> parse_output;
	agent -. &nbsp;continue&nbsp; .-> tools;
	initialize --> agent;
	tools --> agent;
	parse_output --> __end__;
```

</details>

<details>
<summary>Documents</summary>

```mermaid
graph TD;
	__start__ --> initialize;
	agent -. &nbsp;END&nbsp; .-> parse_output;
	agent -. &nbsp;continue&nbsp; .-> tools;
	initialize --> agent;
	tools --> agent;
	parse_output --> __end__;
```

</details>

<details>
<summary>Police report</summary>

```mermaid
graph TD;
	__start__ --> initialize;
	agent -. &nbsp;END&nbsp; .-> parse_output;
	agent -. &nbsp;continue&nbsp; .-> tools;
	initialize --> agent;
	tools --> agent;
	parse_output --> __end__;
```

</details>

<details>
<summary>Damage</summary>

```mermaid
graph TD;
	__start__ --> initialize;
	agent -. &nbsp;END&nbsp; .-> parse_output;
	agent -. &nbsp;continue&nbsp; .-> tools;
	initialize --> agent;
	tools --> agent;
	parse_output --> __end__;
```

</details>

<details>
<summary>Fraud</summary>

```mermaid
graph TD;
	__start__ --> initialize;
	agent -. &nbsp;END&nbsp; .-> parse_output;
	agent -. &nbsp;continue&nbsp; .-> tools;
	initialize --> agent;
	tools --> agent;
	parse_output --> __end__;
```

</details>
