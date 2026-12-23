# dbt Lineage

<!-- Generated. To update: uv run --locked --extra p0b python -m scripts.generate_lineage (README lists what it needs) -->

dlin 0.4.0；`dbt parse` manifest 中的 sources、seeds、models、exposures 與直接依賴。資料品質檢查由 `dbt build` 執行。

```mermaid
flowchart LR
    exposure_house_pricing_p0b_application>"p0b_application"]
    exposure_house_pricing_valuation_training>"valuation_training"]
    model_house_pricing_dq_release_summary["dq_release_summary"]
    model_house_pricing_fct_deal_exclusions["fct_deal_exclusions"]
    model_house_pricing_fct_deal_members["fct_deal_members"]
    model_house_pricing_fct_deal_members_uncleaned["fct_deal_members_uncleaned"]
    model_house_pricing_fct_deals["fct_deals"]
    model_house_pricing_fct_deals_uncleaned["fct_deals_uncleaned"]
    model_house_pricing_fct_located_deals["fct_located_deals"]
    model_house_pricing_fct_points["fct_points"]
    model_house_pricing_int_deals__candidates["int_deals__candidates"]
    model_house_pricing_int_deals__deduped["int_deals__deduped"]
    model_house_pricing_int_deals__flagged["int_deals__flagged"]
    model_house_pricing_int_deals__uncleaned_deduped["int_deals__uncleaned_deduped"]
    model_house_pricing_int_points["int_points"]
    model_house_pricing_mart_sales_counts_by_district["mart_sales_counts_by_district"]
    model_house_pricing_stg_history__links["stg_history__links"]
    model_house_pricing_stg_lvr__build["stg_lvr__build"]
    model_house_pricing_stg_lvr__land["stg_lvr__land"]
    model_house_pricing_stg_lvr__main["stg_lvr__main"]
    model_house_pricing_stg_lvr__park["stg_lvr__park"]
    model_house_pricing_stg_moa__location_villages["stg_moa__location_villages"]
    model_house_pricing_stg_moa__locations["stg_moa__locations"]
    model_house_pricing_stg_moa__source_links["stg_moa__source_links"]
    model_house_pricing_stg_silver__inputs["stg_silver__inputs"]
    model_house_pricing_stg_silver__presale["stg_silver__presale"]
    model_house_pricing_stg_silver__rent["stg_silver__rent"]
    model_house_pricing_stg_silver__sales["stg_silver__sales"]
    seed_house_pricing_rail_segments[/"rail_segments"\]
    seed_house_pricing_rail_stations[/"rail_stations"\]
    seed_house_pricing_silver_building_types[/"silver_building_types"\]
    seed_house_pricing_silver_cancel_none[/"silver_cancel_none"\]
    seed_house_pricing_silver_counties[/"silver_counties"\]
    seed_house_pricing_silver_objects[/"silver_objects"\]
    seed_house_pricing_silver_price_ranges[/"silver_price_ranges"\]
    seed_house_pricing_silver_special_notes[/"silver_special_notes"\]
    seed_house_pricing_silver_uses[/"silver_uses"\]
    source_house_pricing_lvr_raw_build(["lvr_raw.build"])
    source_house_pricing_lvr_raw_land(["lvr_raw.land"])
    source_house_pricing_lvr_raw_main(["lvr_raw.main"])
    source_house_pricing_lvr_raw_park(["lvr_raw.park"])
    source_house_pricing_silver_raw_history_links(["silver_raw.history_links"])
    source_house_pricing_silver_raw_inputs(["silver_raw.inputs"])
    source_house_pricing_silver_raw_moa_location_villages(["silver_raw.moa_location_villages"])
    source_house_pricing_silver_raw_moa_locations(["silver_raw.moa_locations"])
    source_house_pricing_silver_raw_moa_source_links(["silver_raw.moa_source_links"])
    source_house_pricing_silver_raw_presale(["silver_raw.presale"])
    source_house_pricing_silver_raw_rent(["silver_raw.rent"])
    source_house_pricing_silver_raw_sales(["silver_raw.sales"])

    model_house_pricing_fct_deal_exclusions ==>|exposure| exposure_house_pricing_p0b_application
    model_house_pricing_fct_deal_exclusions ==>|exposure| exposure_house_pricing_valuation_training
    model_house_pricing_fct_deal_members ==>|exposure| exposure_house_pricing_valuation_training
    model_house_pricing_fct_deal_members -->|ref| model_house_pricing_fct_located_deals
    model_house_pricing_fct_deal_members_uncleaned ==>|exposure| exposure_house_pricing_valuation_training
    model_house_pricing_fct_deals ==>|exposure| exposure_house_pricing_p0b_application
    model_house_pricing_fct_deals ==>|exposure| exposure_house_pricing_valuation_training
    model_house_pricing_fct_deals -->|ref| model_house_pricing_dq_release_summary
    model_house_pricing_fct_deals_uncleaned ==>|exposure| exposure_house_pricing_valuation_training
    model_house_pricing_fct_located_deals ==>|exposure| exposure_house_pricing_p0b_application
    model_house_pricing_fct_located_deals ==>|exposure| exposure_house_pricing_valuation_training
    model_house_pricing_fct_located_deals -->|ref| model_house_pricing_dq_release_summary
    model_house_pricing_fct_points ==>|exposure| exposure_house_pricing_valuation_training
    model_house_pricing_int_deals__candidates -->|ref| model_house_pricing_int_deals__flagged
    model_house_pricing_int_deals__candidates -->|ref| model_house_pricing_int_deals__uncleaned_deduped
    model_house_pricing_int_deals__deduped -->|ref| model_house_pricing_fct_deal_exclusions
    model_house_pricing_int_deals__deduped -->|ref| model_house_pricing_fct_deal_members
    model_house_pricing_int_deals__deduped -->|ref| model_house_pricing_fct_deals
    model_house_pricing_int_deals__flagged -->|ref| model_house_pricing_int_deals__deduped
    model_house_pricing_int_deals__uncleaned_deduped -->|ref| model_house_pricing_fct_deal_members_uncleaned
    model_house_pricing_int_deals__uncleaned_deduped -->|ref| model_house_pricing_fct_deals_uncleaned
    model_house_pricing_int_points -->|ref| model_house_pricing_fct_located_deals
    model_house_pricing_int_points -->|ref| model_house_pricing_fct_points
    model_house_pricing_stg_history__links -->|ref| model_house_pricing_int_points
    model_house_pricing_stg_lvr__main -->|ref| model_house_pricing_mart_sales_counts_by_district
    model_house_pricing_stg_moa__location_villages -->|ref| model_house_pricing_fct_located_deals
    model_house_pricing_stg_moa__locations -->|ref| model_house_pricing_fct_located_deals
    model_house_pricing_stg_moa__locations -->|ref| model_house_pricing_int_points
    model_house_pricing_stg_moa__source_links -->|ref| model_house_pricing_int_points
    model_house_pricing_stg_silver__inputs -->|ref| model_house_pricing_int_deals__candidates
    model_house_pricing_stg_silver__presale -->|ref| model_house_pricing_int_deals__candidates
    model_house_pricing_stg_silver__rent -->|ref| model_house_pricing_int_deals__candidates
    model_house_pricing_stg_silver__sales -->|ref| model_house_pricing_int_deals__candidates
    seed_house_pricing_silver_building_types -->|ref| model_house_pricing_int_deals__candidates
    seed_house_pricing_silver_cancel_none -->|ref| model_house_pricing_int_deals__candidates
    seed_house_pricing_silver_counties -->|ref| model_house_pricing_int_deals__candidates
    seed_house_pricing_silver_objects -->|ref| model_house_pricing_int_deals__candidates
    seed_house_pricing_silver_price_ranges -->|ref| model_house_pricing_int_deals__flagged
    seed_house_pricing_silver_special_notes -->|ref| model_house_pricing_int_deals__candidates
    seed_house_pricing_silver_uses -->|ref| model_house_pricing_int_deals__candidates
    source_house_pricing_lvr_raw_build -.->|source| model_house_pricing_stg_lvr__build
    source_house_pricing_lvr_raw_land -.->|source| model_house_pricing_stg_lvr__land
    source_house_pricing_lvr_raw_main -.->|source| model_house_pricing_stg_lvr__main
    source_house_pricing_lvr_raw_park -.->|source| model_house_pricing_stg_lvr__park
    source_house_pricing_silver_raw_history_links -.->|source| model_house_pricing_stg_history__links
    source_house_pricing_silver_raw_inputs ==>|exposure| exposure_house_pricing_p0b_application
    source_house_pricing_silver_raw_inputs ==>|exposure| exposure_house_pricing_valuation_training
    source_house_pricing_silver_raw_inputs -.->|source| model_house_pricing_stg_silver__inputs
    source_house_pricing_silver_raw_moa_location_villages -.->|source| model_house_pricing_stg_moa__location_villages
    source_house_pricing_silver_raw_moa_locations -.->|source| model_house_pricing_stg_moa__locations
    source_house_pricing_silver_raw_moa_source_links -.->|source| model_house_pricing_stg_moa__source_links
    source_house_pricing_silver_raw_presale -.->|source| model_house_pricing_stg_silver__presale
    source_house_pricing_silver_raw_rent ==>|exposure| exposure_house_pricing_p0b_application
    source_house_pricing_silver_raw_rent -.->|source| model_house_pricing_stg_silver__rent
    source_house_pricing_silver_raw_sales ==>|exposure| exposure_house_pricing_p0b_application
    source_house_pricing_silver_raw_sales -.->|source| model_house_pricing_stg_silver__sales

    classDef model fill:#4A90D9,stroke:#333,color:#fff
    classDef source fill:#27AE60,stroke:#333,color:#fff
    classDef seed fill:#F39C12,stroke:#333,color:#fff
    classDef exposure fill:#E74C3C,stroke:#333,color:#fff
    class exposure_house_pricing_p0b_application exposure
    class exposure_house_pricing_valuation_training exposure
    class model_house_pricing_dq_release_summary model
    class model_house_pricing_fct_deal_exclusions model
    class model_house_pricing_fct_deal_members model
    class model_house_pricing_fct_deal_members_uncleaned model
    class model_house_pricing_fct_deals model
    class model_house_pricing_fct_deals_uncleaned model
    class model_house_pricing_fct_located_deals model
    class model_house_pricing_fct_points model
    class model_house_pricing_int_deals__candidates model
    class model_house_pricing_int_deals__deduped model
    class model_house_pricing_int_deals__flagged model
    class model_house_pricing_int_deals__uncleaned_deduped model
    class model_house_pricing_int_points model
    class model_house_pricing_mart_sales_counts_by_district model
    class model_house_pricing_stg_history__links model
    class model_house_pricing_stg_lvr__build model
    class model_house_pricing_stg_lvr__land model
    class model_house_pricing_stg_lvr__main model
    class model_house_pricing_stg_lvr__park model
    class model_house_pricing_stg_moa__location_villages model
    class model_house_pricing_stg_moa__locations model
    class model_house_pricing_stg_moa__source_links model
    class model_house_pricing_stg_silver__inputs model
    class model_house_pricing_stg_silver__presale model
    class model_house_pricing_stg_silver__rent model
    class model_house_pricing_stg_silver__sales model
    class seed_house_pricing_rail_segments seed
    class seed_house_pricing_rail_stations seed
    class seed_house_pricing_silver_building_types seed
    class seed_house_pricing_silver_cancel_none seed
    class seed_house_pricing_silver_counties seed
    class seed_house_pricing_silver_objects seed
    class seed_house_pricing_silver_price_ranges seed
    class seed_house_pricing_silver_special_notes seed
    class seed_house_pricing_silver_uses seed
    class source_house_pricing_lvr_raw_build source
    class source_house_pricing_lvr_raw_land source
    class source_house_pricing_lvr_raw_main source
    class source_house_pricing_lvr_raw_park source
    class source_house_pricing_silver_raw_history_links source
    class source_house_pricing_silver_raw_inputs source
    class source_house_pricing_silver_raw_moa_location_villages source
    class source_house_pricing_silver_raw_moa_locations source
    class source_house_pricing_silver_raw_moa_source_links source
    class source_house_pricing_silver_raw_presale source
    class source_house_pricing_silver_raw_rent source
    class source_house_pricing_silver_raw_sales source
```

[完整資料流程](data-flow.md)
