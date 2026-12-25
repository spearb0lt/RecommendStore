{# The Parquet files of one lake table, as a glob DuckDB can read. #}
{% macro lake_files(table) -%}
{{ var('lake_root') | replace("\\", "/") | replace("'", "''") }}/{{ table }}/dt=*/*.parquet
{%- endmacro %}

{# Whether the table has any file yet. An empty lake must build (to empty models), not fail:
   read_parquet raises on a glob that matches nothing. #}
{% macro lake_has_files(table) %}
  {% if execute %}
    {% set found = run_query("select count(*) from glob('" ~ lake_files(table) ~ "')") %}
    {{ return(found.columns[0].values()[0] > 0) }}
  {% else %}
    {{ return(true) }}
  {% endif %}
{% endmacro %}
