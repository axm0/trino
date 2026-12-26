/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package io.trino.plugin.deltalake.transactionlog.checkpoint;

import com.google.common.collect.ImmutableMap;
import io.trino.plugin.deltalake.DeltaLakeColumnMetadata;
import io.trino.plugin.deltalake.transactionlog.AddFileEntry;
import io.trino.plugin.deltalake.transactionlog.statistics.DeltaLakeParquetFileStatistics;
import io.trino.spi.block.BlockBuilder;
import io.trino.spi.block.SqlRow;
import io.trino.spi.block.ValueBlock;
import io.trino.spi.type.RowType;
import io.trino.spi.type.Type;

import java.util.List;
import java.util.Map;
import java.util.Optional;

import static com.google.common.collect.ImmutableMap.toImmutableMap;
import static io.trino.plugin.deltalake.transactionlog.checkpoint.CheckpointSchemaManager.buildNullCountType;
import static io.trino.spi.block.RowValueBuilder.buildRowValue;

/**
 * Converts the statistics of row columns read from a checkpoint to the current table schema.
 * A row value holds its fields by position, and other engines can add, drop and reorder the fields of a column after the checkpoint was written.
 */
final class RowStatisticsConverter
{
    private final Map<String, RowConversion> minMaxConversions;
    private final Map<String, RowConversion> nullCountConversions;

    public RowStatisticsConverter(List<DeltaLakeColumnMetadata> checkpointSchema, List<DeltaLakeColumnMetadata> currentSchema)
    {
        Map<String, Type> currentTypes = currentSchema.stream()
                .collect(toImmutableMap(DeltaLakeColumnMetadata::physicalName, DeltaLakeColumnMetadata::physicalColumnType));
        ImmutableMap.Builder<String, RowConversion> minMaxConversions = ImmutableMap.builder();
        ImmutableMap.Builder<String, RowConversion> nullCountConversions = ImmutableMap.builder();
        for (DeltaLakeColumnMetadata column : checkpointSchema) {
            if (column.physicalColumnType() instanceof RowType source &&
                    currentTypes.get(column.physicalName()) instanceof RowType target &&
                    !source.equals(target)) {
                minMaxConversions.put(column.physicalName(), new RowConversion(source, target));
                nullCountConversions.put(column.physicalName(), new RowConversion(nullCountType(source), nullCountType(target)));
            }
        }
        this.minMaxConversions = minMaxConversions.buildOrThrow();
        this.nullCountConversions = nullCountConversions.buildOrThrow();
    }

    private static RowType nullCountType(RowType type)
    {
        return (RowType) buildNullCountType(Optional.empty(), type).getType();
    }

    public AddFileEntry convert(AddFileEntry entry)
    {
        if (minMaxConversions.isEmpty() || !(entry.getStats().orElse(null) instanceof DeltaLakeParquetFileStatistics statistics)) {
            return entry;
        }
        return new AddFileEntry(
                entry.getPath(),
                entry.getPartitionValues(),
                entry.getCanonicalPartitionValues(),
                entry.getSize(),
                entry.getModificationTime(),
                entry.isDataChange(),
                Optional.empty(),
                Optional.of(new DeltaLakeParquetFileStatistics(
                        statistics.getNumRecords(),
                        statistics.getMinValues().map(values -> convertValues(values, minMaxConversions)),
                        statistics.getMaxValues().map(values -> convertValues(values, minMaxConversions)),
                        statistics.getNullCount().map(values -> convertValues(values, nullCountConversions)),
                        statistics.getTightBounds())),
                entry.getTags(),
                entry.getDeletionVector());
    }

    private static Map<String, Object> convertValues(Map<String, Object> values, Map<String, RowConversion> conversions)
    {
        ImmutableMap.Builder<String, Object> converted = ImmutableMap.builderWithExpectedSize(values.size());
        values.forEach((columnName, value) -> {
            RowConversion conversion = conversions.get(columnName);
            if (conversion != null) {
                value = convertRow(conversion.source(), conversion.target(), (SqlRow) value);
            }
            converted.put(columnName, value);
        });
        return converted.buildOrThrow();
    }

    private static SqlRow convertRow(RowType source, RowType target, SqlRow row)
    {
        List<RowType.Field> sourceFields = source.getFields();
        ImmutableMap.Builder<String, Integer> builder = ImmutableMap.builderWithExpectedSize(sourceFields.size());
        for (int i = 0; i < sourceFields.size(); i++) {
            builder.put(sourceFields.get(i).getName().orElseThrow(), i);
        }
        Map<String, Integer> sourceIndexes = builder.buildOrThrow();

        List<RowType.Field> targetFields = target.getFields();
        return buildRowValue(target, fieldBuilders -> {
            for (int i = 0; i < targetFields.size(); i++) {
                BlockBuilder fieldBuilder = fieldBuilders.get(i);
                Integer sourceIndex = sourceIndexes.get(targetFields.get(i).getName().orElseThrow());
                if (sourceIndex == null) {
                    // The statistics of an added field are unknown
                    fieldBuilder.appendNull();
                    continue;
                }
                writeField(sourceFields.get(sourceIndex).getType(), targetFields.get(i).getType(), row.getUnderlyingFieldBlock(sourceIndex), row.getUnderlyingFieldPosition(sourceIndex), fieldBuilder);
            }
        });
    }

    private static void writeField(Type source, Type target, ValueBlock block, int position, BlockBuilder blockBuilder)
    {
        if (block.isNull(position)) {
            blockBuilder.appendNull();
        }
        else if (source.equals(target)) {
            blockBuilder.append(block, position);
        }
        else if (source instanceof RowType sourceRow && target instanceof RowType targetRow) {
            targetRow.writeObject(blockBuilder, convertRow(sourceRow, targetRow, sourceRow.getObject(block, position)));
        }
        else {
            // Statistics of another type cannot be used
            blockBuilder.appendNull();
        }
    }

    private record RowConversion(RowType source, RowType target) {}
}
