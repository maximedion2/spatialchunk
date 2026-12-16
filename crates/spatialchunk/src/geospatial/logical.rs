// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use arrow_schema::{DataType, Schema};
use async_trait::async_trait;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{
    internal_err, DFSchema, DFSchemaRef, JoinSide, JoinType, NullEquality, Result, ScalarValue,
};
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::context::QueryPlanner;
use datafusion::execution::SessionState;
use datafusion::logical_expr::execution_props::ExecutionProps;
use datafusion::logical_expr::utils::split_conjunction;
use datafusion::logical_expr::{
    binary_expr, Expr, Extension, Join, LogicalPlan, Operator, UserDefinedLogicalNode,
    UserDefinedLogicalNodeCore,
};
use datafusion::optimizer::optimizer::ApplyOrder;
use datafusion::optimizer::{OptimizerConfig, OptimizerRule};
use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
use datafusion::physical_expr::{create_physical_expr, ScalarFunctionExpr};
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::utils::{ColumnIndex, JoinFilter};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::{ExecutionPlan, PhysicalExpr};
use datafusion::physical_planner::{DefaultPhysicalPlanner, ExtensionPlanner, PhysicalPlanner};
use itertools::Itertools;

use super::file_source::geoparquet_file_source::GeoParquetFileSource;
use super::geos::raw_geo::GeoType;
use super::join_predicates::{RelationPredicate, SpatialRelationType};
use super::options::SpatialchunkOptions;
use super::spatial_join_exec::SpatialJoinExec;
use crate::table::scanner::ZarrScan;

//***********************************************************
// A join with a spatial predicate in its filter. The filter holds all
// the join's conditions.
//***********************************************************
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct SpatialJoinNode {
    pub(crate) left: LogicalPlan,
    pub(crate) right: LogicalPlan,
    pub(crate) join_type: JoinType,
    pub(crate) filter: Expr,
    // the schema of the join it replaces.
    pub(crate) schema: DFSchemaRef,
}

// DFSchema isn't PartialOrd, so the schema is left out, it's derived from the
// inputs and the join type anyway.
impl PartialOrd for SpatialJoinNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (&self.left, &self.right, &self.join_type, &self.filter)
            .partial_cmp(&(&other.left, &other.right, &other.join_type, &other.filter))
            .filter(|cmp| *cmp != Ordering::Equal || self == other)
    }
}

impl fmt::Debug for SpatialJoinNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        UserDefinedLogicalNodeCore::fmt_for_explain(self, f)
    }
}

impl UserDefinedLogicalNodeCore for SpatialJoinNode {
    fn name(&self) -> &str {
        "SpatialJoin"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.left, &self.right]
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }

    fn expressions(&self) -> Vec<Expr> {
        vec![self.filter.clone()]
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "SpatialJoin: join_type={}, filter={}",
            self.join_type, self.filter
        )
    }

    // The node's schema is fixed, so the inputs must keep all their columns. the
    // node is created after the projection pushdown has pruned the join's inputs,
    // so nothing is lost.
    fn necessary_children_exprs(&self, _output_columns: &[usize]) -> Option<Vec<Vec<usize>>> {
        let left = (0..self.left.schema().fields().len()).collect();
        let right = (0..self.right.schema().fields().len()).collect();
        Some(vec![left, right])
    }

    fn with_exprs_and_inputs(
        &self,
        mut exprs: Vec<Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> Result<Self> {
        let (Some(filter), true) = (exprs.pop(), exprs.is_empty()) else {
            return internal_err!("SpatialJoinNode expects 1 expression");
        };
        let Ok([left, right]) = <[LogicalPlan; 2]>::try_from(inputs) else {
            return internal_err!("SpatialJoinNode expects 2 inputs");
        };
        Ok(Self {
            left,
            right,
            join_type: self.join_type,
            filter,
            schema: Arc::clone(&self.schema),
        })
    }
}

//***********************************************************
// Replaces a join with a spatial predicate in its filter by a
// `SpatialJoinNode`. It runs after the filter pushdown. A join with
// equality conditions is left as is, so datafusion plans it as a hash
// join later, unless `spatialchunk.prefer_spatial_join` is set.
//***********************************************************
#[derive(Debug, Default)]
pub(crate) struct SpatialJoinRule;

impl OptimizerRule for SpatialJoinRule {
    fn name(&self) -> &str {
        "spatial_join"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Join(join) = plan else {
            return Ok(Transformed::no(plan));
        };
        let prefer_spatial_join = config
            .options()
            .extensions
            .get::<SpatialchunkOptions>()
            .is_some_and(|options| options.prefer_spatial_join);
        let filter = match &join.filter {
            Some(filter)
                if is_spatial_join(&join) && (join.on.is_empty() || prefer_spatial_join) =>
            {
                filter.clone()
            }
            _ => return Ok(Transformed::no(LogicalPlan::Join(join))),
        };

        let eq_op = match join.null_equality {
            NullEquality::NullEqualsNothing => Operator::Eq,
            NullEquality::NullEqualsNull => Operator::IsNotDistinctFrom,
        };
        let filter = join
            .on
            .into_iter()
            .fold(filter, |acc, (l, r)| acc.and(binary_expr(l, eq_op, r)));
        let node = SpatialJoinNode {
            left: Arc::unwrap_or_clone(join.left),
            right: Arc::unwrap_or_clone(join.right),
            join_type: join.join_type,
            filter,
            schema: join.schema,
        };
        Ok(Transformed::yes(LogicalPlan::Extension(Extension {
            node: Arc::new(node),
        })))
    }
}

fn is_spatial_join(join: &Join) -> bool {
    let Some(filter) = &join.filter else {
        return false;
    };
    matches!(
        join.join_type,
        JoinType::Inner | JoinType::Left | JoinType::Right
    ) && !join.null_aware
        && split_conjunction(filter)
            .into_iter()
            .any(|expr| is_spatial_predicate(expr, join.left.schema(), join.right.schema()))
}

// A spatial predicate with each geo operand on a different side of the join, and
// for st_dwithin, a literal distance.
fn is_spatial_predicate(expr: &Expr, left: &DFSchema, right: &DFSchema) -> bool {
    let Expr::ScalarFunction(f) = expr else {
        return false;
    };
    let name = f.name();
    let is_relation = if name.eq_ignore_ascii_case("st_dwithin") {
        matches!(f.args.get(2), Some(Expr::Literal(..)))
    } else {
        SpatialRelationType::from_name(name).is_some()
    };
    if !is_relation || f.args.len() < 2 {
        return false;
    }
    match (side(&f.args[0], left, right), side(&f.args[1], left, right)) {
        (Some(a), Some(b)) => a != b,
        _ => false,
    }
}

// The side of the join all the columns of `expr` are from, None if it has no
// columns or has columns from both sides.
fn side(expr: &Expr, left: &DFSchema, right: &DFSchema) -> Option<JoinSide> {
    let columns = expr.column_refs();
    if columns.is_empty() {
        None
    } else if columns.iter().all(|c| left.has_column(c)) {
        Some(JoinSide::Left)
    } else if columns.iter().all(|c| right.has_column(c)) {
        Some(JoinSide::Right)
    } else {
        None
    }
}
//***********************************************************
// The default physical planner, with `SpatialJoinNode`s planned as
// `SpatialJoinExec`s.
//***********************************************************s
#[derive(Debug)]
pub(crate) struct SpatialJoinQueryPlanner;

#[async_trait]
impl QueryPlanner for SpatialJoinQueryPlanner {
    async fn create_physical_plan(
        &self,
        logical_plan: &LogicalPlan,
        session_state: &SessionState,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        DefaultPhysicalPlanner::with_extension_planners(vec![Arc::new(SpatialJoinPlanner)])
            .create_physical_plan(logical_plan, session_state)
            .await
    }
}

struct SpatialJoinPlanner;

#[async_trait]
impl ExtensionPlanner for SpatialJoinPlanner {
    async fn plan_extension(
        &self,
        _planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        _logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        session_state: &SessionState,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let Some(node) = node.as_any().downcast_ref::<SpatialJoinNode>() else {
            return Ok(None);
        };
        let [left, right] = physical_inputs else {
            return internal_err!("SpatialJoinNode expects 2 inputs");
        };

        // the index is built from the left side, and the right side is pruned
        // against it. swapped, the output columns are put back in the node's
        // order, left then right.
        let swap = should_swap(left, right, session_state);
        let (build, probe, build_schema, probe_schema) = if swap {
            (right, left, node.right.schema(), node.left.schema())
        } else {
            (left, right, node.left.schema(), node.right.schema())
        };
        let (join_type, projection) = if swap {
            let (n_left, n_right) = (left.schema().fields().len(), right.schema().fields().len());
            let projection = (n_right..n_right + n_left).chain(0..n_right).collect();
            (node.join_type.swap(), Some(projection))
        } else {
            (node.join_type, None)
        };

        let join_filter = join_filter(
            &node.filter,
            build_schema,
            probe_schema,
            build,
            probe,
            session_state.execution_props(),
        )?;
        let Some((predicate, remainder)) = split_join_filter(&join_filter)? else {
            return internal_err!("no spatial predicate in the spatial join filter");
        };
        let exec = SpatialJoinExec::try_new(
            Arc::clone(build),
            Arc::clone(probe),
            predicate,
            remainder,
            join_type,
            projection,
        )?;
        Ok(Some(Arc::new(exec)))
    }
}

// Whether the right side should build the index instead. A side whose scan the
// index can prune is kept on the right, otherwise the smaller side goes on the
// left, if the row counts are known. `datafusion.optimizer.join_reordering`
// disables it.
fn should_swap(
    left: &Arc<dyn ExecutionPlan>,
    right: &Arc<dyn ExecutionPlan>,
    session_state: &SessionState,
) -> bool {
    if !session_state.config_options().optimizer.join_reordering {
        return false;
    }
    match (is_prunable(left), is_prunable(right)) {
        (true, false) => return true,
        (false, true) => return false,
        _ => {}
    }
    let num_rows = |plan: &Arc<dyn ExecutionPlan>| {
        plan.partition_statistics(None)
            .ok()
            .and_then(|stats| stats.num_rows.get_value().copied())
    };
    matches!((num_rows(left), num_rows(right)), (Some(l), Some(r)) if l > r)
}

// Whether `plan` reads a zarr store, an icechunk repo or geoparquet files, through
// operators the index's dynamic filter is pushed through.
fn is_prunable(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if plan.downcast_ref::<ZarrScan>().is_some() {
        return true;
    }
    if let Some(source) = plan.downcast_ref::<DataSourceExec>() {
        return source
            .downcast_to_file_source::<GeoParquetFileSource>()
            .is_some();
    }
    let passes_filters = plan.downcast_ref::<ProjectionExec>().is_some()
        || plan.downcast_ref::<FilterExec>().is_some()
        || plan.downcast_ref::<RepartitionExec>().is_some()
        || plan.downcast_ref::<CoalescePartitionsExec>().is_some();
    match plan.children().as_slice() {
        [child] if passes_filters => is_prunable(child),
        _ => false,
    }
}

// The physical join filter of `expr`, like datafusion builds it for its joins,
// evaluated on an intermediate schema of the columns it reads.
fn join_filter(
    expr: &Expr,
    left_schema: &DFSchema,
    right_schema: &DFSchema,
    left: &Arc<dyn ExecutionPlan>,
    right: &Arc<dyn ExecutionPlan>,
    execution_props: &ExecutionProps,
) -> Result<JoinFilter> {
    let columns = expr.column_refs();
    let left_indices: Vec<usize> = columns
        .iter()
        .filter_map(|c| left_schema.index_of_column(c).ok())
        .sorted()
        .collect();
    let right_indices: Vec<usize> = columns
        .iter()
        .filter_map(|c| right_schema.index_of_column(c).ok())
        .sorted()
        .collect();

    let (df_fields, fields): (Vec<_>, Vec<_>) = left_indices
        .iter()
        .map(|&i| {
            (
                left_schema.qualified_field(i),
                left.schema().field(i).clone(),
            )
        })
        .chain(right_indices.iter().map(|&i| {
            (
                right_schema.qualified_field(i),
                right.schema().field(i).clone(),
            )
        }))
        .unzip();
    let df_fields = df_fields
        .into_iter()
        .map(|(qualifier, field)| (qualifier.cloned(), Arc::clone(field)))
        .collect();
    let filter_df_schema = DFSchema::new_with_metadata(df_fields, HashMap::new())?;

    let expr = create_physical_expr(expr, &filter_df_schema, execution_props)?;
    let column_indices = JoinFilter::build_column_indices(left_indices, right_indices);
    Ok(JoinFilter::new(
        expr,
        column_indices,
        Arc::new(Schema::new(fields)),
    ))
}

// A spatial predicate plus any other conditions of the join filter.
type SpatialPredicateMatch = (RelationPredicate, Option<Arc<dyn PhysicalExpr>>);

// Splits the join filter into its spatial predicate, which drives the join, and
// a filter of the other conditions, if any.
fn split_join_filter(jf: &JoinFilter) -> Result<Option<(RelationPredicate, Option<JoinFilter>)>> {
    let Some((predicate, remainder)) =
        extract_spatial_predicate(jf.expression(), jf.column_indices(), jf.schema())?
    else {
        return Ok(None);
    };
    let remainder = remainder.as_ref().map(|expr| remainder_filter(expr, jf));
    Ok(Some((predicate, remainder)))
}

// The join filter of `expr`, keeping only the columns of `jf` that it reads.
fn remainder_filter(expr: &Arc<dyn PhysicalExpr>, jf: &JoinFilter) -> JoinFilter {
    let col_refs = collect_column_references(expr, jf.column_indices());
    let referenced: Vec<(usize, &ColumnIndex)> = jf
        .column_indices()
        .iter()
        .enumerate()
        .filter(|(_, ci)| col_refs.contains(ci))
        .collect();
    let column_indices = referenced.iter().map(|(_, ci)| (*ci).clone()).collect();
    let index_remap: HashMap<usize, usize> = referenced
        .iter()
        .enumerate()
        .map(|(new, (old, _))| (*old, new))
        .collect();
    let old_positions: Vec<usize> = referenced.iter().map(|(old, _)| *old).collect();
    let schema = Arc::new(
        jf.schema()
            .project(&old_positions)
            .expect("the positions come from the filter's own column indices"),
    );
    JoinFilter::new(
        reproject_columns(expr, &index_remap),
        column_indices,
        schema,
    )
}

// Finds a spatial predicate in the filter, the whole filter or one of its AND
// terms, and returns it with the rest of the filter.
fn extract_spatial_predicate(
    expr: &Arc<dyn PhysicalExpr>,
    col_indices: &[ColumnIndex],
    schema: &Schema,
) -> Result<Option<SpatialPredicateMatch>> {
    if let Some(f) = expr.downcast_ref::<ScalarFunctionExpr>() {
        if let Some(pred) = match_relation_predicate(f, col_indices, schema)? {
            return Ok(Some((pred, None)));
        }
    }

    let Some(bin) = expr.downcast_ref::<BinaryExpr>() else {
        return Ok(None);
    };
    if !matches!(bin.op(), Operator::And) {
        return Ok(None);
    }
    let (lhs, rhs) = (bin.left(), bin.right());
    if let Some((pred, rem)) = extract_spatial_predicate(lhs, col_indices, schema)? {
        let remainder: Arc<dyn PhysicalExpr> = match rem {
            Some(r) => Arc::new(BinaryExpr::new(r, Operator::And, Arc::clone(rhs))),
            None => Arc::clone(rhs),
        };
        return Ok(Some((pred, Some(remainder))));
    }
    if let Some((pred, rem)) = extract_spatial_predicate(rhs, col_indices, schema)? {
        let remainder: Arc<dyn PhysicalExpr> = match rem {
            Some(r) => Arc::new(BinaryExpr::new(Arc::clone(lhs), Operator::And, r)),
            None => Arc::clone(lhs),
        };
        return Ok(Some((pred, Some(remainder))));
    }
    Ok(None)
}

fn match_relation_predicate(
    f: &ScalarFunctionExpr,
    col_indices: &[ColumnIndex],
    schema: &Schema,
) -> Result<Option<RelationPredicate>> {
    let args = f.args();
    if args.len() < 2 {
        return Ok(None);
    }

    // st_dwithin carries its distance in the third argument, every other
    // predicate maps by name.
    let name = f.fun().name();
    let relation_type = if name.eq_ignore_ascii_case("st_dwithin") {
        match args.get(2).and_then(literal_f64) {
            Some(distance) => SpatialRelationType::DWithin { distance },
            None => return Ok(None),
        }
    } else {
        match SpatialRelationType::from_name(name) {
            Some(rt) => rt,
            None => return Ok(None),
        }
    };

    let refs0 = collect_column_references(&args[0], col_indices);
    let refs1 = collect_column_references(&args[1], col_indices);
    let Some((side0, side1)) = resolve_sides(&refs0, &refs1) else {
        return Ok(None);
    };

    let field0 = args[0].return_field(schema)?;
    let field1 = args[1].return_field(schema)?;
    let is_geography = GeoType::from_fields(name, &field0, &field1)?.is_geography();

    let arg0 = reproject_for_side(&args[0], col_indices, side0);
    let arg1 = reproject_for_side(&args[1], col_indices, side1);
    Ok(match (side0, side1) {
        (JoinSide::Left, JoinSide::Right) => {
            Some(RelationPredicate::new(arg0, arg1, relation_type).with_is_geography(is_geography))
        }
        // the arguments are in reverse, right side first, so they're swapped,
        // with the opposite relation.
        (JoinSide::Right, JoinSide::Left) => Some(
            RelationPredicate::new(arg1, arg0, relation_type.opposite())
                .with_is_geography(is_geography),
        ),
        _ => None,
    })
}

// A constant f64 from a numeric literal, None for anything else.
pub(crate) fn literal_f64(expr: &Arc<dyn PhysicalExpr>) -> Option<f64> {
    let value = expr.downcast_ref::<Literal>()?.value();
    match value.cast_to(&DataType::Float64).ok()? {
        ScalarValue::Float64(Some(v)) => Some(v),
        _ => None,
    }
}

fn collect_column_references(
    expr: &Arc<dyn PhysicalExpr>,
    col_indices: &[ColumnIndex],
) -> Vec<ColumnIndex> {
    let mut out = Vec::new();
    expr.apply(|node| {
        if let Some(col) = node.downcast_ref::<Column>() {
            out.push(col_indices[col.index()].clone());
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .expect("the closure never fails");
    out
}

fn resolve_sides(refs0: &[ColumnIndex], refs1: &[ColumnIndex]) -> Option<(JoinSide, JoinSide)> {
    let s0 = uniform_side(refs0)?;
    let s1 = uniform_side(refs1)?;
    (s0 != s1).then_some((s0, s1))
}

fn uniform_side(refs: &[ColumnIndex]) -> Option<JoinSide> {
    let first = refs.first()?;
    refs.iter()
        .all(|r| r.side == first.side)
        .then_some(first.side)
}

// `expr` with its columns pointing at the input of `side` instead of the
// filter's intermediate schema.
fn reproject_for_side(
    expr: &Arc<dyn PhysicalExpr>,
    col_indices: &[ColumnIndex],
    side: JoinSide,
) -> Arc<dyn PhysicalExpr> {
    let map: HashMap<usize, usize> = col_indices
        .iter()
        .enumerate()
        .filter_map(|(i, ci)| (ci.side == side).then_some((i, ci.index)))
        .collect();
    reproject_columns(expr, &map)
}

fn reproject_columns(
    expr: &Arc<dyn PhysicalExpr>,
    index_map: &HashMap<usize, usize>,
) -> Arc<dyn PhysicalExpr> {
    Arc::clone(expr)
        .transform_down(|node| {
            if let Some(col) = node.downcast_ref::<Column>() {
                if let Some(&new_idx) = index_map.get(&col.index()) {
                    return Ok(Transformed::yes(
                        Arc::new(Column::new(col.name(), new_idx)) as Arc<dyn PhysicalExpr>
                    ));
                }
            }
            Ok(Transformed::no(node))
        })
        .expect("the closure never fails")
        .data
}

#[cfg(test)]
mod rule_tests {
    use arrow_schema::Field;
    use datafusion::config::ConfigOptions;
    use datafusion::logical_expr::{col, table_scan, LogicalPlanBuilder, ScalarUDF};
    use datafusion::optimizer::OptimizerContext;

    use super::*;
    use crate::geospatial::udfs::StWithinUdf;

    fn scan(name: &str) -> LogicalPlan {
        let schema = Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("geom", DataType::Binary, true),
        ]);
        table_scan(Some(name), &schema, None)
            .unwrap()
            .build()
            .unwrap()
    }

    fn st_within() -> Expr {
        ScalarUDF::from(StWithinUdf::default()).call(vec![col("a.geom"), col("b.geom")])
    }

    // a join of tables a and b, on a.id = b.id if `on_ids`.
    fn join(filter: Expr, on_ids: bool) -> LogicalPlan {
        let keys: (Vec<&str>, Vec<&str>) = if on_ids {
            (vec!["a.id"], vec!["b.id"])
        } else {
            (vec![], vec![])
        };
        LogicalPlanBuilder::from(scan("a"))
            .join(scan("b"), JoinType::Inner, keys, Some(filter))
            .unwrap()
            .build()
            .unwrap()
    }

    fn rewrite(plan: LogicalPlan, prefer_spatial_join: bool) -> Transformed<LogicalPlan> {
        let spatialchunk_options = SpatialchunkOptions {
            prefer_spatial_join,
        };
        let mut options = ConfigOptions::new();
        options.extensions.insert(spatialchunk_options);
        let config = OptimizerContext::new_with_config_options(Arc::new(options));
        SpatialJoinRule.rewrite(plan, &config).unwrap()
    }

    fn spatial_join_node(plan: &LogicalPlan) -> &SpatialJoinNode {
        let LogicalPlan::Extension(extension) = plan else {
            panic!("expected a spatial join node, got {plan}");
        };
        extension
            .node
            .as_any()
            .downcast_ref::<SpatialJoinNode>()
            .unwrap()
    }

    #[test]
    fn test_join_without_spatial_predicate() {
        let res = rewrite(join(col("a.id").gt(col("b.id")), false), false);
        assert!(!res.transformed);
        assert!(matches!(res.data, LogicalPlan::Join(_)));
    }

    #[test]
    fn test_spatial_join() {
        let res = rewrite(join(st_within(), false), false);
        assert!(res.transformed);
        let node = spatial_join_node(&res.data);
        assert_eq!(node.join_type, JoinType::Inner);
        assert_eq!(node.filter, st_within());
    }

    #[test]
    fn test_spatial_join_with_equi_condition() {
        let res = rewrite(join(st_within(), true), false);
        assert!(!res.transformed);
        assert!(matches!(res.data, LogicalPlan::Join(_)));
    }

    #[test]
    fn test_spatial_join_with_equi_condition_prefer_spatial_join() {
        let res = rewrite(join(st_within(), true), true);
        assert!(res.transformed);
        let node = spatial_join_node(&res.data);
        assert_eq!(node.filter, st_within().and(col("a.id").eq(col("b.id"))));
    }

    #[test]
    fn test_not_a_join() {
        let res = rewrite(scan("a"), false);
        assert!(!res.transformed);
        assert!(matches!(res.data, LogicalPlan::TableScan(_)));
    }
}

#[cfg(test)]
mod planner_tests {
    use arrow_schema::{Field, SchemaRef};
    use datafusion::common::stats::Precision;
    use datafusion::common::Statistics;
    use datafusion::datasource::listing::{ListingTableUrl, PartitionedFile};
    use datafusion::datasource::physical_plan::{FileScanConfigBuilder, ParquetSource};
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::execution::{SendableRecordBatchStream, SessionStateBuilder, TaskContext};
    use datafusion::logical_expr::{col, lit, table_scan, LogicalPlanBuilder, ScalarUDF};
    use datafusion::optimizer::OptimizerContext;
    use datafusion::physical_expr::EquivalenceProperties;
    use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
    use datafusion::physical_plan::{DisplayAs, DisplayFormatType, Partitioning, PlanProperties};

    use super::*;
    use crate::geospatial::common::wkb::{geometry_field, GeoMetadata};
    use crate::geospatial::udfs::{StDWithinUdf, StWithinUdf};
    use crate::table::{ZarrTableConfig, ZarrTableUrl};

    // An input with the given row count, it's never executed.
    #[derive(Debug)]
    struct StatsExec {
        schema: SchemaRef,
        num_rows: Option<usize>,
        properties: Arc<PlanProperties>,
    }

    impl StatsExec {
        fn new_stats_exec(schema: SchemaRef, num_rows: Option<usize>) -> Arc<dyn ExecutionPlan> {
            let properties = PlanProperties::new(
                EquivalenceProperties::new(Arc::clone(&schema)),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Incremental,
                Boundedness::Bounded,
            );
            Arc::new(Self {
                schema,
                num_rows,
                properties: Arc::new(properties),
            })
        }
    }

    impl DisplayAs for StatsExec {
        fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
            write!(f, "StatsExec")
        }
    }

    impl ExecutionPlan for StatsExec {
        fn name(&self) -> &str {
            "StatsExec"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            &self.properties
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![]
        }

        fn with_new_children(
            self: Arc<Self>,
            _children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            Ok(self)
        }

        fn execute(
            &self,
            _partition: usize,
            _context: Arc<TaskContext>,
        ) -> Result<SendableRecordBatchStream> {
            unimplemented!("never executed")
        }

        fn partition_statistics(&self, _partition: Option<usize>) -> Result<Arc<Statistics>> {
            let stats = Statistics::new_unknown(&self.schema);
            Ok(Arc::new(match self.num_rows {
                Some(n) => stats.with_num_rows(Precision::Exact(n)),
                None => stats,
            }))
        }
    }

    // A table with an id and a geometry column, prefixed with the table name, so
    // that both sides' columns are distinct.
    fn schema(table: &str) -> SchemaRef {
        schema_with_tag(table, true)
    }

    fn schema_with_tag(table: &str, tagged: bool) -> SchemaRef {
        let geom_name = format!("{table}_geom");
        let geom = if tagged {
            geometry_field(&geom_name, DataType::Binary, true, &GeoMetadata::default())
        } else {
            Arc::new(Field::new(geom_name, DataType::Binary, true))
        };
        Arc::new(Schema::new(vec![
            Arc::new(Field::new(format!("{table}_id"), DataType::Int64, true)),
            geom,
        ]))
    }

    fn zarr_scan(table: &str) -> Arc<dyn ExecutionPlan> {
        let url = ListingTableUrl::parse("file:///nonexistent/store").unwrap();
        let config = ZarrTableConfig::new(ZarrTableUrl::ZarrStore { url }, schema(table));
        Arc::new(ZarrScan::new(config, None))
    }

    fn geoparquet_scan(table: &str, num_rows: usize) -> Arc<dyn ExecutionPlan> {
        let schema = schema(table);
        let source = Arc::new(GeoParquetFileSource::new(ParquetSource::new(Arc::clone(
            &schema,
        ))));
        let config = FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), source)
            .with_file(PartitionedFile::new("nonexistent.parquet", 1))
            .with_statistics(
                Statistics::new_unknown(&schema).with_num_rows(Precision::Exact(num_rows)),
            )
            .build();
        DataSourceExec::from_data_source(config)
    }

    fn st_within() -> Expr {
        ScalarUDF::from(StWithinUdf::default()).call(vec![col("a.a_geom"), col("b.b_geom")])
    }

    // The node of `a JOIN b ON st_within(a.a_geom, b.b_geom)`.
    fn spatial_join_node() -> SpatialJoinNode {
        spatial_join_node_with(st_within(), JoinType::Inner, true)
    }

    // The node of `a JOIN b ON filter`.
    fn spatial_join_node_with(filter: Expr, join_type: JoinType, tagged: bool) -> SpatialJoinNode {
        let scan = |table: &str| {
            table_scan(Some(table), &schema_with_tag(table, tagged), None)
                .unwrap()
                .build()
                .unwrap()
        };
        let keys: (Vec<&str>, Vec<&str>) = (vec![], vec![]);
        let join = LogicalPlanBuilder::from(scan("a"))
            .join(scan("b"), join_type, keys, Some(filter))
            .unwrap()
            .build()
            .unwrap();

        let plan = SpatialJoinRule
            .rewrite(join, &OptimizerContext::new())
            .unwrap()
            .data;
        let LogicalPlan::Extension(extension) = plan else {
            panic!("expected a spatial join node");
        };
        let node = extension.node.as_any().downcast_ref::<SpatialJoinNode>();
        node.unwrap().clone()
    }

    async fn plan(
        node: &dyn UserDefinedLogicalNode,
        left: &Arc<dyn ExecutionPlan>,
        right: &Arc<dyn ExecutionPlan>,
    ) -> Option<Arc<dyn ExecutionPlan>> {
        try_plan(node, left, right).await.unwrap()
    }

    async fn try_plan(
        node: &dyn UserDefinedLogicalNode,
        left: &Arc<dyn ExecutionPlan>,
        right: &Arc<dyn ExecutionPlan>,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let state = SessionStateBuilder::new().with_default_features().build();
        SpatialJoinPlanner
            .plan_extension(
                &DefaultPhysicalPlanner::default(),
                node,
                &[],
                &[Arc::clone(left), Arc::clone(right)],
                &state,
            )
            .await
    }

    // Checks the spatial join's build side, and its relation, from the left
    // side's point of view. the output columns are always in the node's order.
    fn assert_spatial_join(
        plan: Arc<dyn ExecutionPlan>,
        build: &Arc<dyn ExecutionPlan>,
        relation_type: SpatialRelationType,
    ) {
        let exec = plan.downcast_ref::<SpatialJoinExec>().unwrap();
        assert!(Arc::ptr_eq(exec.children()[0], build));
        assert_eq!(exec.predicate.relation_type, relation_type);
        let names: Vec<_> = plan
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(names, ["a_id", "a_geom", "b_id", "b_geom"]);
    }

    // Some other extension node, left to other planners.
    #[derive(Debug, PartialEq, Eq, Hash)]
    struct OtherNode(DFSchemaRef);

    impl PartialOrd for OtherNode {
        fn partial_cmp(&self, _other: &Self) -> Option<Ordering> {
            None
        }
    }

    impl UserDefinedLogicalNodeCore for OtherNode {
        fn name(&self) -> &str {
            "Other"
        }

        fn inputs(&self) -> Vec<&LogicalPlan> {
            vec![]
        }

        fn schema(&self) -> &DFSchemaRef {
            &self.0
        }

        fn expressions(&self) -> Vec<Expr> {
            vec![]
        }

        fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
            write!(f, "Other")
        }

        fn with_exprs_and_inputs(
            &self,
            _exprs: Vec<Expr>,
            _inputs: Vec<LogicalPlan>,
        ) -> Result<Self> {
            Ok(Self(Arc::clone(&self.0)))
        }
    }

    #[tokio::test]
    async fn test_not_a_spatial_join_node() {
        let node = OtherNode(Arc::new(DFSchema::empty()));
        let left = StatsExec::new_stats_exec(schema("a"), None);
        let right = StatsExec::new_stats_exec(schema("b"), None);
        assert!(plan(&node, &left, &right).await.is_none());
    }

    #[tokio::test]
    async fn test_no_stats() {
        let left = StatsExec::new_stats_exec(schema("a"), None);
        let right = StatsExec::new_stats_exec(schema("b"), None);
        let res = plan(&spatial_join_node(), &left, &right).await.unwrap();
        assert_spatial_join(res, &left, SpatialRelationType::Within);
    }

    #[tokio::test]
    async fn test_larger_left_side_is_swapped() {
        let left = StatsExec::new_stats_exec(schema("a"), Some(1000));
        let right = StatsExec::new_stats_exec(schema("b"), Some(10));
        let res = plan(&spatial_join_node(), &left, &right).await.unwrap();
        assert_spatial_join(res, &right, SpatialRelationType::Contains);
    }

    #[tokio::test]
    async fn test_zarr_scan_is_moved_to_the_probe_side() {
        let left = zarr_scan("a");
        let right = StatsExec::new_stats_exec(schema("b"), None);
        let res = plan(&spatial_join_node(), &left, &right).await.unwrap();
        assert_spatial_join(res, &right, SpatialRelationType::Contains);
    }

    #[tokio::test]
    async fn test_untagged_geometries_are_rejected() {
        let node = spatial_join_node_with(st_within(), JoinType::Inner, false);
        let left = StatsExec::new_stats_exec(schema_with_tag("a", false), None);
        let right = StatsExec::new_stats_exec(schema_with_tag("b", false), None);
        let err = try_plan(&node, &left, &right).await.unwrap_err();
        assert!(
            err.to_string().contains(
                "expected a geometry column tagged 'geoarrow.wkb' \
                 (use st_geomfromwkb / st_geomfromwkt), got a plain Binary column"
            ),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn test_dwithin_distance() {
        let filter = ScalarUDF::from(StDWithinUdf::default()).call(vec![
            col("a.a_geom"),
            col("b.b_geom"),
            lit(5.0),
        ]);
        let node = spatial_join_node_with(filter, JoinType::Inner, true);
        let left = StatsExec::new_stats_exec(schema("a"), None);
        let right = StatsExec::new_stats_exec(schema("b"), None);
        let res = plan(&node, &left, &right).await.unwrap();
        assert_spatial_join(res, &left, SpatialRelationType::DWithin { distance: 5.0 });
    }

    #[tokio::test]
    async fn test_left_join() {
        let node = spatial_join_node_with(st_within(), JoinType::Left, true);
        let left = StatsExec::new_stats_exec(schema("a"), None);
        let right = StatsExec::new_stats_exec(schema("b"), None);
        let res = plan(&node, &left, &right).await.unwrap();
        assert_eq!(
            res.downcast_ref::<SpatialJoinExec>().unwrap().join_type,
            JoinType::Left
        );
        assert_spatial_join(res, &left, SpatialRelationType::Within);
    }

    #[tokio::test]
    async fn test_geoparquet_scan_stays_on_the_probe_side() {
        // the row counts alone would swap the sides.
        let left = StatsExec::new_stats_exec(schema("a"), Some(1000));
        let right = geoparquet_scan("b", 10);
        let res = plan(&spatial_join_node(), &left, &right).await.unwrap();
        assert_spatial_join(res, &left, SpatialRelationType::Within);
    }
}
