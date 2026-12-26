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
package io.trino.operator;

import com.google.common.collect.ImmutableList;
import io.airlift.slice.Slices;
import io.trino.Session;
import io.trino.block.BlockAssertions;
import io.trino.spi.Page;
import io.trino.spi.PageBuilder;
import io.trino.spi.block.Block;
import io.trino.spi.block.BlockBuilder;
import io.trino.spi.block.DictionaryBlock;
import io.trino.spi.block.LongArrayBlock;
import io.trino.spi.block.RunLengthEncodedBlock;
import io.trino.spi.block.ValueBlock;
import io.trino.spi.block.VariableWidthBlock;
import io.trino.spi.type.Type;
import io.trino.spi.type.TypeOperators;
import io.trino.testing.TestingSession;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
import java.util.stream.IntStream;
import java.util.stream.LongStream;
import java.util.stream.Stream;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static io.airlift.slice.SizeOf.sizeOfCharArray;
import static io.airlift.slice.SizeOf.sizeOfIntArray;
import static io.airlift.slice.SizeOf.sizeOfLongArray;
import static io.trino.block.BlockAssertions.createIntsBlock;
import static io.trino.block.BlockAssertions.createLongSequenceBlock;
import static io.trino.block.BlockAssertions.createLongsBlock;
import static io.trino.block.BlockAssertions.createStringSequenceBlock;
import static io.trino.block.BlockAssertions.createStringsBlock;
import static io.trino.block.BlockAssertions.createTypedLongsBlock;
import static io.trino.operator.GroupByHash.createGroupByHash;
import static io.trino.operator.GroupByHash.shouldCacheHashValue;
import static io.trino.operator.InterpretedHashGenerator.createPagePrefixHashGenerator;
import static io.trino.operator.UpdateMemory.NOOP;
import static io.trino.spi.type.BigintType.BIGINT;
import static io.trino.spi.type.DateType.DATE;
import static io.trino.spi.type.DecimalType.createDecimalType;
import static io.trino.spi.type.IntegerType.INTEGER;
import static io.trino.spi.type.SmallintType.SMALLINT;
import static io.trino.spi.type.TinyintType.TINYINT;
import static io.trino.spi.type.VarcharType.VARCHAR;
import static java.lang.Math.clamp;
import static java.lang.Math.max;
import static java.lang.Math.min;
import static java.util.Collections.nCopies;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

public class TestGroupByHash
{
    private static final int MAX_GROUP_ID = 500;
    private static final Session TEST_SESSION = TestingSession.testSessionBuilder().build();
    // the reservations to group 1,000,000 consecutive integers: one for the first hash table, which has 2048 slots and replaces the
    // dense table at the first key, and 10 to double it until it has 2048 * 1024 slots
    private static final int LONG_EXPECTED_REHASH = 11;
    // to group 60,000 consecutive integers, only the array of keys in the order of their group ids grows, from 1024 to 65,535
    private static final int DENSE_LONG_EXPECTED_REHASH = 7;
    // the first rehash moves from the initial capacity to 2048, which has room for a batch of 1024, and the last one moves
    // to 2048 * 1024, which is 1 initial rehash + 10 additional rehashes
    private static final int VARCHAR_EXPECTED_REHASH = 11;

    // every type that LongGroupByHash supports, with its smallest and largest value
    private static final List<LongKeyType> LONG_KEY_TYPES = ImmutableList.of(
            new LongKeyType(BIGINT, Long.MIN_VALUE, Long.MAX_VALUE),
            new LongKeyType(INTEGER, Integer.MIN_VALUE, Integer.MAX_VALUE),
            new LongKeyType(SMALLINT, Short.MIN_VALUE, Short.MAX_VALUE),
            new LongKeyType(TINYINT, Byte.MIN_VALUE, Byte.MAX_VALUE),
            new LongKeyType(DATE, Integer.MIN_VALUE, Integer.MAX_VALUE),
            new LongKeyType(createDecimalType(18, 2), -999_999_999_999_999_999L, 999_999_999_999_999_999L));

    private record LongKeyType(Type type, long minValue, long maxValue) {}

    private enum GroupByHashType
    {
        /**
         * LongGroupByHash with consecutive keys, which stay in its dense table until there are too many for it
         */
        DENSE,
        /**
         * LongGroupByHash with keys so far apart that the second one replaces the dense table with a hash table
         */
        HASH,
        FLAT;

        /**
         * Creates a block with a different key for each value.
         */
        public Block createKeys(Long... values)
        {
            return createLongsBlock(Arrays.stream(values)
                    .map(value -> value == null || this != HASH ? value : (Long) (value * 1_000_003))
                    .toArray(Long[]::new));
        }

        public Block createKeySequence(int start, int end)
        {
            return createKeys(LongStream.range(start, end).boxed().toArray(Long[]::new));
        }

        public GroupByHash createGroupByHash()
        {
            return createGroupByHash(100, NOOP);
        }

        public GroupByHash createGroupByHash(int expectedSize, UpdateMemory updateMemory)
        {
            return switch (this) {
                case DENSE, HASH -> new LongGroupByHash(BIGINT, expectedSize, updateMemory);
                case FLAT -> new FlatGroupByHash(
                        ImmutableList.of(BIGINT),
                        false,
                        expectedSize,
                        true,
                        new FlatHashStrategyCompiler(new TypeOperators(), new NullSafeHashCompiler(new TypeOperators())),
                        updateMemory);
            };
        }
    }

    @Test
    public void testAddPage()
    {
        for (GroupByHashType groupByHashType : GroupByHashType.values()) {
            GroupByHash groupByHash = groupByHashType.createGroupByHash();
            for (int tries = 0; tries < 2; tries++) {
                for (int value = 0; value < MAX_GROUP_ID; value++) {
                    Block block = groupByHashType.createKeys((long) value);
                    Page page = new Page(block);
                    for (int addValuesTries = 0; addValuesTries < 10; addValuesTries++) {
                        groupByHash.addPage(page).process();
                        assertThat(groupByHash.getGroupCount()).isEqualTo(tries == 0 ? value + 1 : MAX_GROUP_ID);

                        // add the page again using get group ids and make sure the group count didn't change
                        int[] groupIds = getGroupIds(groupByHash, page);
                        assertThat(groupByHash.getGroupCount()).isEqualTo(tries == 0 ? value + 1 : MAX_GROUP_ID);

                        // verify the first position
                        assertThat(groupIds.length).isEqualTo(1);
                        int groupId = groupIds[0];
                        assertThat(groupId).isEqualTo(value);
                    }
                }
            }
        }
    }

    @Test
    public void testRunLengthEncodedInputPage()
    {
        for (GroupByHashType groupByHashType : GroupByHashType.values()) {
            GroupByHash groupByHash = groupByHashType.createGroupByHash();
            for (int value = 0; value < 3; value++) {
                Block block = groupByHashType.createKeys((long) value);
                Page page = new Page(RunLengthEncodedBlock.create(block, 2));

                groupByHash.addPage(page).process();

                assertThat(groupByHash.getGroupCount()).isEqualTo(value + 1);

                Work<int[]> work = groupByHash.getGroupIds(page);
                if (groupByHashType == GroupByHashType.FLAT) {
                    assertThat(work).isInstanceOf(FlatGroupByHash.GetRunLengthEncodedGroupIdsWork.class);
                }
                else {
                    assertThat(work).isInstanceOf(LongGroupByHash.GetRunLengthEncodedGroupIdsWork.class);
                }
                work.process();
                int[] groupIds = work.getResult();

                assertThat(groupByHash.getGroupCount()).isEqualTo(value + 1);
                assertThat(groupIds.length).isEqualTo(2);
                assertThat(groupIds[0]).isEqualTo(value);
                assertThat(groupIds[1]).isEqualTo(value);
            }
        }
    }

    @Test
    public void testDictionaryInputPage()
    {
        for (GroupByHashType groupByHashType : GroupByHashType.values()) {
            GroupByHash groupByHash = groupByHashType.createGroupByHash();
            Block block = groupByHashType.createKeys(0L, 1L);
            int[] ids = {0, 0, 1, 1};
            Page page = new Page(DictionaryBlock.create(ids.length, block, ids));

            groupByHash.addPage(page).process();

            assertThat(groupByHash.getGroupCount()).isEqualTo(2);

            int[] groupIds = getGroupIds(groupByHash, page);
            assertThat(groupByHash.getGroupCount()).isEqualTo(2);
            assertThat(groupIds.length).isEqualTo(4);
            assertThat(groupIds[0]).isEqualTo(0);
            assertThat(groupIds[1]).isEqualTo(0);
            assertThat(groupIds[2]).isEqualTo(1);
            assertThat(groupIds[3]).isEqualTo(1);
        }
    }

    @Test
    public void testNullGroup()
    {
        for (GroupByHashType groupByHashType : GroupByHashType.values()) {
            GroupByHash groupByHash = groupByHashType.createGroupByHash();

            Block block = groupByHashType.createKeys(0L, null);
            Page page = new Page(block);
            // assign null a groupId (which is one since is it the second value added)
            assertThat(getGroupIds(groupByHash, page))
                    .containsExactly(0, 1);

            // Add enough values to force a rehash
            block = groupByHashType.createKeySequence(1, 132748);
            page = new Page(block);
            groupByHash.addPage(page).process();

            block = createLongsBlock((Long) null);
            // null groupId will be 0 (as set above)
            assertThat(getGroupIds(groupByHash, new Page(block)))
                    .containsExactly(1);
        }
    }

    @Test
    public void testGetGroupIds()
    {
        for (GroupByHashType groupByHashType : GroupByHashType.values()) {
            GroupByHash groupByHash = groupByHashType.createGroupByHash();
            for (int tries = 0; tries < 2; tries++) {
                for (int value = 0; value < MAX_GROUP_ID; value++) {
                    Page page = new Page(groupByHashType.createKeys((long) value));
                    for (int addValuesTries = 0; addValuesTries < 10; addValuesTries++) {
                        int[] groupIds = getGroupIds(groupByHash, page);
                        assertThat(groupByHash.getGroupCount()).isEqualTo(tries == 0 ? value + 1 : MAX_GROUP_ID);
                        assertThat(groupIds.length).isEqualTo(1);
                        long groupId = groupIds[0];
                        assertThat(groupId).isEqualTo(value);
                    }
                }
            }
        }
    }

    @Test
    public void testAppendTo()
    {
        for (GroupByHashType groupByHashType : GroupByHashType.values()) {
            Block valuesBlock = groupByHashType.createKeySequence(0, 100);
            GroupByHash groupByHash = groupByHashType.createGroupByHash();

            int[] groupIds = getGroupIds(groupByHash, new Page(valuesBlock));
            for (int i = 0; i < valuesBlock.getPositionCount(); i++) {
                assertThat(groupIds[i]).isEqualTo(i);
            }
            assertThat(groupByHash.getGroupCount()).isEqualTo(100);

            PageBuilder pageBuilder = new PageBuilder(ImmutableList.of(BIGINT));
            for (int i = 0; i < groupByHash.getGroupCount(); i++) {
                pageBuilder.declarePosition();
                groupByHash.appendValuesTo(i, pageBuilder);
            }
            Page page = pageBuilder.build();
            // Ensure that all blocks have the same positionCount
            for (int i = 0; i < page.getChannelCount(); i++) {
                assertThat(page.getBlock(i).getPositionCount()).isEqualTo(100);
            }
            assertThat(page.getPositionCount()).isEqualTo(100);
            BlockAssertions.assertBlockEquals(BIGINT, page.getBlock(0), valuesBlock);
        }
    }

    @Test
    public void testAppendToMultipleTuplesPerGroup()
    {
        for (GroupByHashType groupByHashType : GroupByHashType.values()) {
            List<Long> values = new ArrayList<>();
            for (long i = 0; i < 100; i++) {
                values.add(i % 50);
            }
            Block valuesBlock = groupByHashType.createKeys(values.toArray(Long[]::new));

            GroupByHash groupByHash = groupByHashType.createGroupByHash();
            groupByHash.getGroupIds(new Page(valuesBlock)).process();
            assertThat(groupByHash.getGroupCount()).isEqualTo(50);

            PageBuilder pageBuilder = new PageBuilder(ImmutableList.of(BIGINT));
            for (int i = 0; i < groupByHash.getGroupCount(); i++) {
                pageBuilder.declarePosition();
                groupByHash.appendValuesTo(i, pageBuilder);
            }
            Page outputPage = pageBuilder.build();
            assertThat(outputPage.getPositionCount()).isEqualTo(50);
            BlockAssertions.assertBlockEquals(BIGINT, outputPage.getBlock(0), groupByHashType.createKeySequence(0, 50));
        }
    }

    @Test
    public void testLongKeyTypes()
    {
        LONG_KEY_TYPES.forEach(keyType -> assertLongKeyType(keyType.type(), keyType.minValue(), keyType.maxValue()));
    }

    private static void assertLongKeyType(Type type, long minValue, long maxValue)
    {
        // small ranges around zero and at both ends of the type, which grow to both sides, or away from the end
        for (long center : new long[] {0, minValue, maxValue}) {
            Set<Long> values = new LinkedHashSet<>();
            for (int distance = 0; distance <= 2_000; distance++) {
                if (center >= minValue + distance) {
                    values.add(center - distance);
                }
                if (center <= maxValue - distance) {
                    values.add(center + distance);
                }
            }
            assertLongKeys(type, values);
        }

        Set<Long> values = new LinkedHashSet<>(List.of(0L, minValue, maxValue));
        for (long i = 1; i <= 2_000; i++) {
            // multiples of 2^40 differ only in bits that a weak hash ignores
            LongStream.of(i, -i, i << 40)
                    .filter(value -> value >= minValue && value <= maxValue)
                    .forEach(values::add);
        }
        assertLongKeys(type, values);

        // the smallest key does not follow the largest one
        GroupByHash groupByHash = createLongGroupByHash(type);
        assertThat(getGroupIds(groupByHash, new Page(createTypedLongsBlock(type, maxValue)))).containsExactly(0);
        assertThat(getGroupIds(groupByHash, new Page(createTypedLongsBlock(type, minValue)))).containsExactly(1);
        assertThat(getGroupIds(groupByHash, new Page(createTypedLongsBlock(type, 0L, minValue, maxValue)))).containsExactly(2, 1, 0);
    }

    private static void assertLongKeys(Type type, Set<Long> values)
    {
        BlockBuilder blockBuilder = type.createBlockBuilder(null, values.size() + 2);
        // the keys are regions of larger blocks, so they do not start at the beginning of the array
        type.writeLong(blockBuilder, 1);
        values.forEach(value -> type.writeLong(blockBuilder, value));
        ValueBlock nonNullKeys = blockBuilder.buildValueBlock().getRegion(1, values.size());
        assertThat(nonNullKeys.getValidityBitmap()).isEmpty();
        // null is a different group than zero
        blockBuilder.appendNull();
        Block keys = blockBuilder.build().getRegion(1, values.size() + 1);
        int keyCount = keys.getPositionCount();
        int[] expectedGroupIds = IntStream.range(0, keyCount).toArray();

        GroupByHash groupByHash = createLongGroupByHash(type);

        // group ids are assigned in the order the keys are first seen, and do not change as the table grows
        int half = keyCount / 2;
        assertThat(getGroupIds(groupByHash, new Page(keys.getRegion(0, half)))).isEqualTo(Arrays.copyOf(expectedGroupIds, half));
        int initialCapacity = groupByHash.getCapacity();
        GroupByHash copy = groupByHash.copy();
        assertThat(getGroupIds(groupByHash, new Page(keys.getRegion(half, keyCount - half)))).isEqualTo(Arrays.copyOfRange(expectedGroupIds, half, keyCount));
        assertThat(getGroupIds(groupByHash, new Page(keys))).isEqualTo(expectedGroupIds);
        // a page is read in batches, and tinyint has too few keys to fill one without repeating them
        int[] repeatedKeys = IntStream.range(0, 3_000).map(position -> position % keyCount).toArray();
        assertThat(getGroupIds(groupByHash, new Page(keys.copyPositions(repeatedKeys, 0, repeatedKeys.length)))).isEqualTo(repeatedKeys);
        assertThat(groupByHash.getGroupCount()).isEqualTo(keyCount);

        // adding a page has its own loops, and so does a block without nulls
        GroupByHash added = createLongGroupByHash(type);
        assertThat(added.addPage(new Page(nonNullKeys.getRegion(0, half))).process()).isTrue();
        assertThat(added.addPage(new Page(keys)).process()).isTrue();
        assertThat(added.addPage(new Page(nonNullKeys)).process()).isTrue();
        assertThat(added.getGroupCount()).isEqualTo(keyCount);
        assertThat(getGroupIds(added, new Page(nonNullKeys))).isEqualTo(Arrays.copyOf(expectedGroupIds, keyCount - 1));
        assertThat(getGroupIds(added, new Page(keys))).isEqualTo(expectedGroupIds);

        // the copy has only the groups that existed when it was made
        assertThat(copy.getGroupCount()).isEqualTo(half);
        assertThat(copy.getCapacity()).isEqualTo(initialCapacity);
        assertThat(getGroupIds(copy, new Page(DictionaryBlock.create(keyCount, keys, expectedGroupIds)))).isEqualTo(expectedGroupIds);

        // the hash must match the one used to partition and to merge spilled groups
        InterpretedHashGenerator hashGenerator = createPagePrefixHashGenerator(ImmutableList.of(type), new NullSafeHashCompiler(new TypeOperators()));
        for (int groupId = 0; groupId < keyCount; groupId++) {
            assertThat(groupByHash.getRawHash(groupId)).isEqualTo(hashGenerator.hashPosition(groupId, new Page(keys)));
        }

        long sizeBeforeOutput = groupByHash.getEstimatedSize();
        groupByHash.startReleasingOutput();
        assertThat(groupByHash.getEstimatedSize()).isLessThan(sizeBeforeOutput);
        assertThatThrownBy(() -> groupByHash.addPage(new Page(keys)))
                .isInstanceOf(IllegalStateException.class)
                .hasMessage("already releasing output");

        PageBuilder pageBuilder = new PageBuilder(ImmutableList.of(type));
        for (int groupId = 0; groupId < half; groupId++) {
            groupByHash.appendValuesTo(groupId, pageBuilder);
        }
        groupByHash.appendValuesTo(half, keyCount - half, pageBuilder);
        pageBuilder.declarePositions(keyCount);
        Block output = pageBuilder.build().getBlock(0);
        assertThat(output).isInstanceOf(keys.getClass());
        BlockAssertions.assertBlockEquals(type, output, keys);
    }

    private static GroupByHash createLongGroupByHash(Type type)
    {
        GroupByHash groupByHash = createGroupByHash(TEST_SESSION, ImmutableList.of(type), false, 1, new FlatHashStrategyCompiler(new TypeOperators(), new NullSafeHashCompiler(new TypeOperators())), NOOP);
        assertThat(groupByHash).isInstanceOf(LongGroupByHash.class);
        return groupByHash;
    }

    @Test
    public void testDenseTableReplacedWithHashTable()
    {
        for (Type type : List.of(BIGINT, INTEGER)) {
            // null and as many consecutive keys as the dense table can hold
            BlockBuilder blockBuilder = type.createBlockBuilder(null, 65_535);
            blockBuilder.appendNull();
            for (int key = 0; key < 65_534; key++) {
                type.writeLong(blockBuilder, key - 40_000);
            }
            Page page = new Page(blockBuilder.build());
            int[] expectedGroupIds = IntStream.range(0, 65_535).toArray();
            GroupByHash groupByHash = createLongGroupByHash(type);
            assertThat(getGroupIds(groupByHash, page)).isEqualTo(expectedGroupIds);
            assertThat(groupByHash.getCapacity()).isEqualTo(65_534);

            // one key too many, between keys that have a group
            blockBuilder = type.createBlockBuilder(null, 5);
            type.writeLong(blockBuilder, -40_000);
            type.writeLong(blockBuilder, 25_533);
            type.writeLong(blockBuilder, 25_534);
            blockBuilder.appendNull();
            type.writeLong(blockBuilder, -39_999);
            assertThat(getGroupIds(groupByHash, new Page(blockBuilder.build()))).containsExactly(1, 65_534, 65_535, 0, 2);
            assertThat(groupByHash.getCapacity()).isEqualTo(131_072);
            assertThat(getGroupIds(groupByHash, page)).isEqualTo(expectedGroupIds);
        }

        // half of the slots are free after these keys, and do not count when a key on the other side needs one
        for (int direction : new int[] {1, -1}) {
            GroupByHash groupByHash = createLongGroupByHash(BIGINT);
            getGroupIds(groupByHash, new Page(createLongsBlock(0)));
            getGroupIds(groupByHash, new Page(createLongsBlock(LongStream.rangeClosed(1, 32_768).map(key -> key * direction).boxed().toList())));
            assertThat(getGroupIds(groupByHash, new Page(createLongsBlock(-direction)))).containsExactly(32_769);
            assertThat(groupByHash.getCapacity()).isEqualTo(65_534);
        }
    }

    @Test
    public void testDenseCombinationLookupOfFarKey()
    {
        Page page = createCombinationsPage().getRegion(0, 60_000);
        int[] groupIds = IntStream.range(0, page.getPositionCount()).map(position -> position / 2).toArray();
        FlatGroupByHash groupByHash = createTwoKeyGroupByHash();
        assertThat(getGroupIds(groupByHash, page)).isEqualTo(groupIds);
        assertThat(groupByHash.getDenseSlotCount()).isEqualTo(32_768);
        long sizeWithLookup = groupByHash.getEstimatedSize();

        // the output does not need the lookup
        FlatGroupByHash released = (FlatGroupByHash) groupByHash.copy();
        assertThat(released.getDenseSlotCount()).isEqualTo(32_768);
        released.startReleasingOutput();
        assertThat(released.getDenseSlotCount()).isZero();

        // the lookup is dropped at a key that is too far from the others, here one with the low bits of another key
        assertThat(getGroupIds(groupByHash, new Page(createIntsBlock(1), createLongsBlock((1L << 32) + 1)))).containsExactly(30_000);
        assertThat(groupByHash.getDenseSlotCount()).isZero();
        // the hash table has its own buffer, for the hashes of a batch
        assertThat(groupByHash.getEstimatedSize()).isLessThan(sizeWithLookup - sizeOfCharArray(32_768) + sizeOfLongArray(1024));
        assertThat(getGroupIds(groupByHash, page)).isEqualTo(groupIds);
    }

    @Test
    public void testDenseCombinationLookupOfTooManyGroups()
    {
        // the lookup does not have the groups of the first page, so there can be more groups than it can number
        FlatGroupByHash groupByHash = createTwoKeyGroupByHash();
        Page encoded = new Page(RunLengthEncodedBlock.create(createIntsBlock(1_000_000), 100), createLongSequenceBlock(0, 100));
        int[] encodedGroupIds = IntStream.range(0, 100).toArray();
        assertThat(getGroupIds(groupByHash, encoded)).isEqualTo(encodedGroupIds);

        // the last batch passes the limit, and the next page drops the lookup
        Page combinations = createCombinationsPage();
        int[] groupIds = IntStream.range(0, combinations.getPositionCount()).map(position -> 100 + position / 2).toArray();
        assertThat(getGroupIds(groupByHash, combinations)).isEqualTo(groupIds);
        assertThat(groupByHash.getDenseSlotCount()).isEqualTo(65_536);
        assertThat(getGroupIds(groupByHash, combinations)).isEqualTo(groupIds);
        assertThat(groupByHash.getDenseSlotCount()).isZero();
        assertThat(getGroupIds(groupByHash, encoded)).isEqualTo(encodedGroupIds);
    }

    /**
     * Creates every combination of two columns, which have null and 255 keys each, twice in a row.
     */
    private static Page createCombinationsPage()
    {
        BlockBuilder firstBuilder = INTEGER.createBlockBuilder(null, 131_072);
        BlockBuilder secondBuilder = BIGINT.createBlockBuilder(null, 131_072);
        for (int combination = 0; combination < 65_536; combination++) {
            for (int i = 0; i < 2; i++) {
                appendNullOrLong(INTEGER, firstBuilder, combination >> 8);
                appendNullOrLong(BIGINT, secondBuilder, combination & 0xFF);
            }
        }
        return new Page(firstBuilder.build(), secondBuilder.build());
    }

    @Test
    public void testDenseCombinationLookupFreeSlotsDoNotCount()
    {
        // 17 * 2,000 keys get 32 * 2,048 slots, and another key below them fits when only the slots in use count
        FlatGroupByHash groupByHash = createTwoKeyGroupByHash();
        Page page = new Page(
                createIntsBlock(IntStream.range(0, 2_000).map(position -> position % 17).boxed().toList()),
                createLongSequenceBlock(0, 2_000));
        // as many rows as there are slots, so that the lookup can be built again
        for (int rows = 0; rows < 65_536; rows += page.getPositionCount()) {
            getGroupIds(groupByHash, page);
        }
        assertThat(groupByHash.getDenseSlotCount()).isEqualTo(65_536);
        assertThat(getGroupIds(groupByHash, new Page(createIntsBlock(-1), createLongsBlock(0)))).containsExactly(2_000);
        assertThat(groupByHash.getDenseSlotCount()).isEqualTo(65_536);
    }

    @Test
    public void testDenseCombinationLookupRarelyRebuilt()
    {
        // the first page gets 2 * 128 slots, and the hash table finds the far key until the lookup has seen as many rows
        Page nearKeys = new Page(createIntsBlock(nCopies(100, 0)), createLongSequenceBlock(0, 100));
        Page farKey = new Page(createIntsBlock(0), createLongsBlock(1_000));
        FlatGroupByHash groupByHash = createTwoKeyGroupByHash();
        for (int expectedSlotCount : new int[] {256, 256, 2 * 1_024}) {
            getGroupIds(groupByHash, nearKeys);
            assertThat(getGroupIds(groupByHash, farKey)).containsExactly(100);
            assertThat(groupByHash.getDenseSlotCount()).isEqualTo(expectedSlotCount);
        }

        // one column has a new key in every page, until there are too many combinations
        groupByHash = createTwoKeyGroupByHash();
        Block flags = createIntsBlock(0, 1, 0, 1, 0, 1, 0, 1);
        List<Integer> slotCounts = new ArrayList<>();
        for (int key = 0; key < 25_000; key++) {
            Block keys = createLongsBlock(nCopies(flags.getPositionCount(), (long) key));
            assertThat(getGroupIds(groupByHash, new Page(flags, keys))).startsWith(key * 2, key * 2 + 1);
            int slotCount = groupByHash.getDenseSlotCount();
            if (slotCounts.isEmpty() || slotCounts.getLast() != slotCount) {
                slotCounts.add(slotCount);
            }
        }
        // the slots double up to 4 * 16,384, then the key gets as many as still fit, 3 * 21,845, and at last the lookup is dropped
        assertThat(slotCounts).containsExactly(8, 16, 32, 64, 128, 256, 512, 1_024, 2_048, 4_096, 8_192, 16_384, 32_768, 65_536, 65_535, 0);
    }

    private static void appendNullOrLong(Type type, BlockBuilder blockBuilder, int value)
    {
        if (value == 0) {
            blockBuilder.appendNull();
        }
        else {
            type.writeLong(blockBuilder, value);
        }
    }

    private static FlatGroupByHash createTwoKeyGroupByHash()
    {
        return new FlatGroupByHash(ImmutableList.of(INTEGER, BIGINT), false, 1, true, new FlatHashStrategyCompiler(new TypeOperators(), new NullSafeHashCompiler(new TypeOperators())), NOOP);
    }

    /**
     * Compares the groups of random keys with a map. The range of the keys moves from page to page, and sometimes jumps or touches
     * an end of the type.
     */
    @Test
    public void testRandomIntegerKeys()
    {
        FlatHashStrategyCompiler hashStrategyCompiler = new FlatHashStrategyCompiler(new TypeOperators(), new NullSafeHashCompiler(new TypeOperators()));
        for (int seed = 0; seed < 2_000; seed++) {
            testRandomIntegerKeys(new Random(seed), hashStrategyCompiler);
        }
    }

    private static void testRandomIntegerKeys(Random random, FlatHashStrategyCompiler hashStrategyCompiler)
    {
        // small enough ranges for the dense lookup of several keys, most of the time
        int columnCount = 1 + random.nextInt(3);
        List<RandomKeys> columns = Stream.generate(() -> new RandomKeys(random, 1 << random.nextInt(16 / columnCount)))
                .limit(columnCount)
                .collect(toImmutableList());
        List<Type> types = columns.stream().map(RandomKeys::type).collect(toImmutableList());
        // refuses some of the requests for memory
        AtomicBoolean refused = new AtomicBoolean();
        GroupByHash groupByHash = createGroupByHash(types, random.nextBoolean(), 1, true, hashStrategyCompiler, () -> {
            refused.set(random.nextInt(3) == 0);
            return !refused.get();
        });
        Map<List<Object>, Integer> expectedGroups = new LinkedHashMap<>();
        for (int i = 0; i < 8; i++) {
            GroupByHash original = groupByHash;
            if (random.nextInt(4) == 0) {
                groupByHash = original.copy();
            }

            Page page = createRandomPage(random, columns);
            int[] expectedGroupIds = new int[page.getPositionCount()];
            for (int position = 0; position < expectedGroupIds.length; position++) {
                List<Object> key = readRow(types, page, position);
                expectedGroups.putIfAbsent(key, expectedGroups.size());
                expectedGroupIds[position] = expectedGroups.get(key);
            }
            if (random.nextInt(3) == 0) {
                processUnlessRefused(groupByHash.addPage(page), refused);
            }
            else {
                Work<int[]> work = groupByHash.getGroupIds(page);
                processUnlessRefused(work, refused);
                assertThat(work.getResult()).isEqualTo(expectedGroupIds);
            }
            if (original != groupByHash) {
                // other groups of the original must not reach the copy
                processUnlessRefused(original.addPage(createRandomPage(random, columns)), refused);
            }
            assertThat(groupByHash.getGroupCount()).isEqualTo(expectedGroups.size());
        }

        groupByHash.startReleasingOutput();
        PageBuilder pageBuilder = new PageBuilder(types);
        groupByHash.appendValuesTo(0, expectedGroups.size(), pageBuilder);
        pageBuilder.declarePositions(expectedGroups.size());
        Page output = pageBuilder.build();
        assertThat(IntStream.range(0, output.getPositionCount()).mapToObj(position -> readRow(types, output, position)))
                .containsExactlyElementsOf(expectedGroups.keySet());
    }

    private static void processUnlessRefused(Work<?> work, AtomicBoolean refused)
    {
        while (!work.process()) {
            // a page stops early only for memory
            assertThat(refused.getAndSet(false)).isTrue();
        }
    }

    private static Page createRandomPage(Random random, List<RandomKeys> columns)
    {
        // some pages have more than one batch
        int positionCount = 1 + random.nextInt(random.nextInt(5) == 0 ? 3_000 : 50);
        return new Page(columns.stream()
                .map(column -> column.nextBlock(positionCount))
                .toArray(Block[]::new));
    }

    private static List<Object> readRow(List<Type> types, Page page, int position)
    {
        List<Object> row = new ArrayList<>();
        for (int channel = 0; channel < types.size(); channel++) {
            Block block = page.getBlock(channel);
            row.add(block.isNull(position) ? null : types.get(channel).getLong(block, position));
        }
        return row;
    }

    /**
     * The keys of one column.
     */
    private static class RandomKeys
    {
        private final Random random;
        private final LongKeyType keyType;
        private final int span;
        private final boolean nullable;
        private long center;

        public RandomKeys(Random random, int span)
        {
            this.random = random;
            keyType = LONG_KEY_TYPES.get(random.nextInt(LONG_KEY_TYPES.size()));
            this.span = (int) min(span, keyType.maxValue());
            nullable = random.nextBoolean();
            jump();
        }

        public Type type()
        {
            return keyType.type();
        }

        private void jump()
        {
            center = switch (random.nextInt(4)) {
                case 0 -> keyType.minValue();
                case 1 -> keyType.maxValue();
                case 2 -> 0;
                // of any magnitude
                default -> random.nextLong(keyType.minValue(), keyType.maxValue()) >> random.nextInt(Long.SIZE);
            };
        }

        public Block nextBlock(int positionCount)
        {
            if (random.nextInt(20) == 0) {
                jump();
            }
            else if (random.nextInt(3) == 0) {
                center = nextValue();
            }
            return switch (random.nextInt(6)) {
                case 0 -> RunLengthEncodedBlock.create(nextValues(1), positionCount);
                case 1 -> {
                    ValueBlock dictionary = nextValues(1 + random.nextInt(20));
                    yield DictionaryBlock.create(positionCount, dictionary, random.ints(positionCount, 0, dictionary.getPositionCount()).toArray());
                }
                default -> nextValues(positionCount);
            };
        }

        private ValueBlock nextValues(int positionCount)
        {
            // a region, which does not start at the beginning of the array
            BlockBuilder blockBuilder = keyType.type().createBlockBuilder(null, positionCount + 1);
            for (int i = 0; i < positionCount + 1; i++) {
                if (nullable && random.nextInt(10) == 0) {
                    blockBuilder.appendNull();
                }
                else {
                    keyType.type().writeLong(blockBuilder, nextValue());
                }
            }
            return blockBuilder.buildValueBlock().getRegion(1, positionCount);
        }

        private long nextValue()
        {
            int distance = random.nextInt(-span, span + 1);
            return clamp(center, keyType.minValue() - min(distance, 0), keyType.maxValue() - max(distance, 0)) + distance;
        }
    }

    @Test
    public void testForceRehash()
    {
        for (GroupByHashType groupByHashType : GroupByHashType.values()) {
            // Create a page with positionCount >> expected size of groupByHash
            Block valuesBlock = groupByHashType.createKeySequence(0, 100);

            // Create GroupByHash with tiny size
            GroupByHash groupByHash = groupByHashType.createGroupByHash(4, NOOP);
            // the hash table for keys that are far apart is created with room for the page that needs it
            groupByHash.getGroupIds(new Page(valuesBlock.getRegion(0, 2))).process();
            groupByHash.getGroupIds(new Page(valuesBlock)).process();

            // Ensure that all groups are present in GroupByHash
            int groupCount = groupByHash.getGroupCount();
            for (int groupId : getGroupIds(groupByHash, new Page(valuesBlock))) {
                assertThat(groupId).isLessThan(groupCount);
            }
        }
    }

    @Test
    public void testUpdateMemoryVarchar()
    {
        Type type = VARCHAR;

        // Create a page with positionCount >> expected size of groupByHash
        Block valuesBlock = createStringSequenceBlock(0, 1_000_000);

        // Create GroupByHash with tiny size
        AtomicInteger rehashCount = new AtomicInteger();
        GroupByHash groupByHash = createGroupByHash(ImmutableList.of(type), shouldCacheHashValue(false, ImmutableList.of(type)), 1, false, new FlatHashStrategyCompiler(new TypeOperators(), new NullSafeHashCompiler(new TypeOperators())), () -> {
            rehashCount.incrementAndGet();
            return true;
        });
        groupByHash.addPage(new Page(valuesBlock)).process();

        // assert we call update memory twice every time we rehash; the rehash count = log2(length / FILL_RATIO)
        assertThat(rehashCount.get()).isEqualTo(2 * VARCHAR_EXPECTED_REHASH);
    }

    @Test
    public void testUpdateMemoryBigint()
    {
        testUpdateMemoryBigint(1_000_000, LONG_EXPECTED_REHASH, 0);
        // the dense table keeps its 65,534 slots, and its buffer for the group ids of a batch
        testUpdateMemoryBigint(60_000, DENSE_LONG_EXPECTED_REHASH, sizeOfCharArray(65_534) + sizeOfIntArray(1024));
    }

    /**
     * @param keptArraysSize the size of the arrays that a rehash does not replace
     */
    private static void testUpdateMemoryBigint(int keyCount, int expectedRehash, long keptArraysSize)
    {
        // Create a page with positionCount >> expected size of groupByHash
        Page page = new Page(createLongSequenceBlock(0, keyCount));

        // Create GroupByHash with tiny size
        AtomicReference<GroupByHash> groupByHash = new AtomicReference<>();
        List<Long> sizes = new ArrayList<>();
        groupByHash.set(new LongGroupByHash(BIGINT, 1, () -> sizes.add(groupByHash.get().getEstimatedSize())));
        long emptySize = groupByHash.get().getEstimatedSize();
        assertThat(groupByHash.get().addPage(page).process()).isTrue();

        // assert we call update memory twice every time we rehash
        assertThat(sizes).hasSize(2 * expectedRehash);
        long previousSize = emptySize;
        for (int rehash = 0; rehash < expectedRehash; rehash++) {
            // the first call reserves the page and the larger arrays, and at the second call these have replaced the old ones
            long reservedArraysSize = sizes.get(2 * rehash) - previousSize - page.getRetainedSizeInBytes();
            long size = sizes.get(2 * rehash + 1);
            assertThat(reservedArraysSize).isGreaterThanOrEqualTo(size - emptySize - keptArraysSize);
            previousSize = size;
        }
        assertThat(groupByHash.get().getEstimatedSize()).isGreaterThan(sizeOfIntArray(keyCount));
    }

    @Test
    public void testReleaseMemoryOnOutput()
    {
        Type type = VARCHAR;
        // values expands into multiple slabs of FlatGroupByHash records
        Block valuesBlock = createStringSequenceBlock(0, 1_000_000);

        GroupByHash groupByHash = createGroupByHash(ImmutableList.of(type), shouldCacheHashValue(false, ImmutableList.of(type)), 10_000, false, new FlatHashStrategyCompiler(new TypeOperators(), new NullSafeHashCompiler(new TypeOperators())), () -> true);
        assertThat(groupByHash.addPage(new Page(valuesBlock)).process()).isTrue();
        assertThat(groupByHash.getGroupCount()).isEqualTo(valuesBlock.getPositionCount());

        long memoryUsageAfterInput = groupByHash.getEstimatedSize();
        groupByHash.startReleasingOutput();
        // memory usage should have decreased from dropping the hash table
        long memoryUsageAfterReleasingOutput = groupByHash.getEstimatedSize();
        // single immediate release of memory for the directory
        assertThat(memoryUsageAfterReleasingOutput).isLessThan(memoryUsageAfterInput);

        // no more inputs accepted after switching to releasing output
        assertThatThrownBy(() -> groupByHash.addPage(new Page(valuesBlock)).process())
                .isInstanceOf(IllegalStateException.class)
                .hasMessage("already releasing output");
        assertThatThrownBy(() -> groupByHash.startReleasingOutput())
                .isInstanceOf(IllegalStateException.class)
                .hasMessage("already releasing output");

        PageBuilder pageBuilder = new PageBuilder(ImmutableList.of(type));
        int groupId = 0;
        // the first slab of FlatGroupByHash holds 16,384 records of 24 bytes
        for (; groupId < 16_384; groupId++) {
            groupByHash.appendValuesTo(groupId, pageBuilder);
            pageBuilder.declarePosition();
        }
        pageBuilder.build();
        // No memory released yet after completing the first slab
        assertThat(groupByHash.getEstimatedSize()).isEqualTo(memoryUsageAfterReleasingOutput);

        groupByHash.appendValuesTo(groupId++, pageBuilder);
        pageBuilder.declarePosition();
        // Memory released
        long memoryUsageAfterFirstRelease = groupByHash.getEstimatedSize();
        assertThat(memoryUsageAfterFirstRelease).isLessThan(memoryUsageAfterReleasingOutput);
        assertThatThrownBy(() -> groupByHash.getRawHash(0))
                .isInstanceOf(IllegalStateException.class)
                .hasMessage("groupId already released");

        while (groupId < valuesBlock.getPositionCount()) {
            int count = min(1_000, valuesBlock.getPositionCount() - groupId);
            groupByHash.appendValuesTo(groupId, count, pageBuilder);
            pageBuilder.declarePositions(count);
            groupId += count;
        }
        // More memory released
        assertThat(groupByHash.getEstimatedSize()).isLessThan(memoryUsageAfterFirstRelease);
        BlockAssertions.assertBlockEquals(type, pageBuilder.build().getBlock(0), valuesBlock);
    }

    @Test
    public void testMemoryReservationYield()
    {
        // Create a page with positionCount >> expected size of groupByHash
        int length = 1_000_000;
        testMemoryReservationYield(VARCHAR, createStringSequenceBlock(0, length), length, VARCHAR_EXPECTED_REHASH);
        testMemoryReservationYield(BIGINT, createLongSequenceBlock(0, length), length, LONG_EXPECTED_REHASH);
        testMemoryReservationYield(INTEGER, createIntsBlock(IntStream.range(0, length).boxed().toList()), length, LONG_EXPECTED_REHASH);

        int denseLength = 60_000;
        testMemoryReservationYield(BIGINT, createLongSequenceBlock(0, denseLength), denseLength, DENSE_LONG_EXPECTED_REHASH);
    }

    private static void testMemoryReservationYield(Type type, Block valuesBlock, int length, int expectedRehash)
    {
        Page page = new Page(valuesBlock);
        AtomicInteger currentQuota = new AtomicInteger(0);
        AtomicInteger allowedQuota = new AtomicInteger(6);
        UpdateMemory updateMemory = () -> {
            if (currentQuota.get() < allowedQuota.get()) {
                currentQuota.getAndIncrement();
                return true;
            }
            return false;
        };
        int yields = 0;

        // test addPage
        GroupByHash groupByHash = createGroupByHash(ImmutableList.of(type), shouldCacheHashValue(false, ImmutableList.of(type)), 1, false, new FlatHashStrategyCompiler(new TypeOperators(), new NullSafeHashCompiler(new TypeOperators())), updateMemory);
        boolean finish = false;
        Work<?> addPageWork = groupByHash.addPage(page);
        while (!finish) {
            finish = addPageWork.process();
            if (!finish) {
                assertThat(currentQuota.get()).isEqualTo(allowedQuota.get());
                // assert if we are blocked, we are going to be blocked again without changing allowedQuota
                assertThat(addPageWork.process()).isFalse();
                assertThat(currentQuota.get()).isEqualTo(allowedQuota.get());
                yields++;
                allowedQuota.getAndAdd(6);
            }
        }

        // assert there is not anything missing
        assertThat(length).isEqualTo(groupByHash.getGroupCount());
        // assert we yield for every 3 rehashes
        // currentQuota is essentially the count we have successfully rehashed multiplied by 2 (as updateMemory is called twice per rehash)
        assertThat(currentQuota.get()).isEqualTo(2 * expectedRehash);
        assertThat(currentQuota.get() / 3 / 2).isEqualTo(yields);

        // test getGroupIds
        currentQuota.set(0);
        allowedQuota.set(6);
        yields = 0;
        groupByHash = createGroupByHash(ImmutableList.of(type), shouldCacheHashValue(false, ImmutableList.of(type)), 1, false, new FlatHashStrategyCompiler(new TypeOperators(), new NullSafeHashCompiler(new TypeOperators())), updateMemory);

        finish = false;
        Work<int[]> getGroupIdsWork = groupByHash.getGroupIds(page);
        while (!finish) {
            finish = getGroupIdsWork.process();
            if (!finish) {
                assertThat(currentQuota.get()).isEqualTo(allowedQuota.get());
                // assert if we are blocked, we are going to be blocked again without changing allowedQuota
                assertThat(getGroupIdsWork.process()).isFalse();
                assertThat(currentQuota.get()).isEqualTo(allowedQuota.get());
                yields++;
                allowedQuota.getAndAdd(6);
            }
        }
        // assert there is not anything missing
        assertThat(length).isEqualTo(groupByHash.getGroupCount());
        assertThat(length).isEqualTo(getGroupIdsWork.getResult().length);
        // rehash count is the same as above
        assertThat(currentQuota.get()).isEqualTo(2 * expectedRehash);
        assertThat(currentQuota.get() / 3 / 2).isEqualTo(yields);
    }

    @Test
    public void testLargeTableFindsKeysOfSameBatch()
    {
        int groupCount = 100_000;
        // each new key comes three times in a row, but for an older key in between
        long[] keys = IntStream.range(0, groupCount * 4)
                .mapToLong(position -> position % 4 == 1 ? position / 8 : position / 4)
                .toArray();
        Page page = new Page(new LongArrayBlock(keys.length, Optional.empty(), keys));
        // the groups are numbered in the order of their first position
        int[] expectedGroupIds = Arrays.stream(keys).mapToInt(Math::toIntExact).toArray();

        FlatHashStrategyCompiler hashStrategyCompiler = new FlatHashStrategyCompiler(new TypeOperators(), new NullSafeHashCompiler(new TypeOperators()));
        for (boolean cacheHashValue : new boolean[] {false, true}) {
            AtomicInteger availableUpdates = new AtomicInteger();
            FlatGroupByHash groupByHash = new FlatGroupByHash(
                    ImmutableList.of(BIGINT),
                    cacheHashValue,
                    1,
                    false,
                    hashStrategyCompiler,
                    () -> availableUpdates.getAndDecrement() > 0);

            Work<?> addPage = groupByHash.addPage(page);
            // every growth waits for memory first, and adds nothing while it waits
            while (!addPage.process()) {
                int groupCountWhenBlocked = groupByHash.getGroupCount();
                assertThat(addPage.process()).isFalse();
                assertThat(groupByHash.getGroupCount()).isEqualTo(groupCountWhenBlocked);
                // a growth asks once for the memory, and once more when it is done
                availableUpdates.set(2);
            }
            assertThat(groupByHash.getGroupCount()).isEqualTo(groupCount);
            assertThat(groupByHash.hasProbedInBatches()).isTrue();

            Work<int[]> getGroupIds = groupByHash.getGroupIds(page);
            assertThat(getGroupIds.process()).isTrue();
            assertThat(getGroupIds.getResult()).isEqualTo(expectedGroupIds);
            assertThat(groupByHash.getGroupCount()).isEqualTo(groupCount);
        }
    }

    @Test
    public void testInputChargedUntilHashIsDone()
    {
        for (GroupByHashType groupByHashType : GroupByHashType.values()) {
            // a small region shares, and so retains, its block's whole backing array
            Page page = new Page(groupByHashType.createKeySequence(0, 1_000_000).getRegion(0, 10_000));
            Page compactPage = new Page(page.getBlock(0).copyRegion(0, page.getPositionCount()));
            var compactAdded = groupByHashType.createGroupByHash(1, NOOP);
            assertThat(compactAdded.addPage(compactPage).process()).isTrue();
            var compactGroupIds = groupByHashType.createGroupByHash(1, NOOP);
            getGroupIds(compactGroupIds, compactPage);

            var added = measurePageCharges(groupByHashType, page, false);
            var compact = measurePageCharges(groupByHashType, compactPage, false);
            var groupIds = measurePageCharges(groupByHashType, page, true);

            // while it waits, the hash is charged for the page and, when requested, for the group ids it will return
            assertThat(added.whileWaiting() - compact.whileWaiting()).isEqualTo(page.getRetainedSizeInBytes() - compactPage.getRetainedSizeInBytes());
            // the dense table has a buffer of one batch for group ids that are not requested
            long ignoredGroupIdsSize = groupByHashType == GroupByHashType.FLAT ? 0 : sizeOfIntArray(1024);
            assertThat(groupIds.whileWaiting() - (added.whileWaiting() - ignoredGroupIdsSize)).isEqualTo(sizeOfIntArray(page.getPositionCount()));

            // once the caller has the group ids, or the page is added, the hash is charged only for what it keeps
            assertThat(added.whenDone()).isEqualTo(compactAdded.getEstimatedSize());
            assertThat(groupIds.whenDone()).isEqualTo(compactGroupIds.getEstimatedSize());
        }
    }

    @Test
    public void testRefusedGrowthReleasedWithOutput()
    {
        // FlatGroupByHash checks capacity before inserting, so only the long hash can finish a page after a refused growth
        assertRefusedGrowthReleasedWithOutput(GroupByHashType.DENSE, 0);
        assertRefusedGrowthReleasedWithOutput(GroupByHashType.HASH, 2);
    }

    /**
     * @param groupCount the number of groups after which one more fills the table
     */
    private static void assertRefusedGrowthReleasedWithOutput(GroupByHashType groupByHashType, int groupCount)
    {
        AtomicBoolean memoryAvailable = new AtomicBoolean(true);
        GroupByHash groupByHash = groupByHashType.createGroupByHash(1, memoryAvailable::get);
        for (long value = 0; value < groupCount; value++) {
            assertThat(groupByHash.addPage(new Page(groupByHashType.createKeys(value))).process()).isTrue();
        }
        memoryAvailable.set(false);
        GroupByHash neverGrown = groupByHash.copy();
        neverGrown.startReleasingOutput();

        // the value reaches maxFill, which asks to grow and is refused, but the page is done
        Page page = new Page(RunLengthEncodedBlock.create(groupByHashType.createKeys((long) groupCount), 10_000));
        Work<int[]> work = groupByHash.getGroupIds(page);
        assertThat(work.process()).isTrue();
        work.getResult();
        // it still has the reservation, which includes the group ids of the page
        assertThat(groupByHash.getEstimatedSize()).isGreaterThan(sizeOfIntArray(page.getPositionCount()));

        // a hash releasing its output no longer grows, so it is charged only for what it keeps
        groupByHash.startReleasingOutput();
        assertThat(groupByHash.getEstimatedSize()).isEqualTo(neverGrown.getEstimatedSize());
    }

    @Test
    public void testDictionaryChargedOnce()
    {
        int[] ids = IntStream.range(0, 1_000).toArray();
        for (GroupByHashType groupByHashType : GroupByHashType.values()) {
            Block backingBlock = groupByHashType.createKeySequence(0, 1_000_000);
            Block compactDictionary = groupByHashType.createKeySequence(0, 1_500);
            // a small region shares, and so retains, its block's whole backing array
            Block largeDictionary = backingBlock.getRegion(0, 1_500);
            // the same backing block, with more dictionary entries the page does not use, but in the same dense range of 2048 keys
            Block widerDictionary = backingBlock.getRegion(0, 2_000);
            long dictionarySizeDifference = largeDictionary.getRetainedSizeInBytes() - compactDictionary.getRetainedSizeInBytes();
            PageCharges compact = measurePageCharges(groupByHashType, new Page(DictionaryBlock.create(ids.length, compactDictionary, ids)), true);
            PageCharges large = measurePageCharges(groupByHashType, new Page(DictionaryBlock.create(ids.length, largeDictionary, ids)), true);
            PageCharges wider = measurePageCharges(groupByHashType, new Page(DictionaryBlock.create(ids.length, widerDictionary, ids)), true);

            // while waiting, the dictionary is charged once: the page in progress excludes the dictionary the look-back holds
            assertThat(large.whileWaiting() - compact.whileWaiting()).isEqualTo(dictionarySizeDifference);
            // the hash keeps the dictionary of the page to look up later pages that share it
            assertThat(large.whenDone() - compact.whenDone()).isEqualTo(dictionarySizeDifference);
            // along with a group id slot for every dictionary entry
            assertThat(wider.whenDone() - large.whenDone()).isEqualTo(sizeOfIntArray(2_000) - sizeOfIntArray(1_500));
        }
    }

    @Test
    public void testDictionaryCombinationsChargedOnce()
    {
        Block backingBlock = createLongSequenceBlock(0, 1_000_000);
        Block compactDictionary = createLongSequenceBlock(0, 100);
        Block compactValue = createLongsBlock(0L);
        // a small region shares, and so retains, its block's whole backing array
        Block largeDictionary = backingBlock.getRegion(0, 100);
        Block largeValue = backingBlock.getRegion(0, 1);
        long sizeDifference = largeDictionary.getRetainedSizeInBytes() - compactDictionary.getRetainedSizeInBytes() +
                largeValue.getRetainedSizeInBytes() - compactValue.getRetainedSizeInBytes();
        int[] ids = IntStream.range(0, 1_000).map(position -> position % 100).toArray();
        for (boolean getGroupIds : new boolean[] {false, true}) {
            PageCharges compact = measurePageCharges(
                    updateMemory -> createFlatGroupByHash(2, updateMemory),
                    new Page(DictionaryBlock.create(ids.length, compactDictionary, ids), RunLengthEncodedBlock.create(compactValue, ids.length)),
                    getGroupIds);
            PageCharges large = measurePageCharges(
                    updateMemory -> createFlatGroupByHash(2, updateMemory),
                    new Page(DictionaryBlock.create(ids.length, largeDictionary, ids), RunLengthEncodedBlock.create(largeValue, ids.length)),
                    getGroupIds);

            // the dictionary and the run-length encoded value are charged once, both while waiting and when kept for later pages
            assertThat(large.whileWaiting() - compact.whileWaiting()).isEqualTo(sizeDifference);
            assertThat(large.whenDone() - compact.whenDone()).isEqualTo(sizeDifference);
            // a flush does not free them, nor the group id of each combination
            assertThat(large.lookBackWhenDone() - compact.lookBackWhenDone()).isEqualTo(sizeDifference);
            assertThat(large.lookBackWhenDone()).isGreaterThan(largeDictionary.getRetainedSizeInBytes() + largeValue.getRetainedSizeInBytes() + sizeOfIntArray(100));
        }
    }

    private static PageCharges measurePageCharges(GroupByHashType groupByHashType, Page page, boolean getGroupIds)
    {
        return measurePageCharges(updateMemory -> groupByHashType.createGroupByHash(1, updateMemory), page, getGroupIds);
    }

    private static PageCharges measurePageCharges(Function<UpdateMemory, GroupByHash> groupByHashFactory, Page page, boolean getGroupIds)
    {
        var memoryAvailable = new AtomicBoolean();
        var groupByHash = groupByHashFactory.apply(memoryAvailable::get);

        // the page outgrows the table, which reports its size and waits for memory
        Work<?> work = getGroupIds ? groupByHash.getGroupIds(page) : groupByHash.addPage(page);
        assertThat(work.process()).isFalse();
        long whileWaiting = groupByHash.getEstimatedSize();

        memoryAvailable.set(true);
        assertThat(work.process()).isTrue();
        if (getGroupIds) {
            work.getResult();
        }
        PageCharges charges = new PageCharges(whileWaiting, groupByHash.getEstimatedSize(), groupByHash.getDictionaryLookBackSizeInBytes());

        // there are no later pages to look up once the output starts
        groupByHash.startReleasingOutput();
        assertThat(groupByHash.getDictionaryLookBackSizeInBytes()).isZero();
        return charges;
    }

    private record PageCharges(long whileWaiting, long whenDone, long lookBackWhenDone) {}

    @Test
    public void testEncodedInputReleasedWhenDone()
    {
        Block dictionary = createLongSequenceBlock(0, 10);
        // each large block retains a backing array its rows do not use
        Block largeRle = RunLengthEncodedBlock.create(createLongSequenceBlock(0, 1_000_000).getRegion(0, 1), 10_000);
        Block compactRle = RunLengthEncodedBlock.create(createLongsBlock(0L), 10_000);
        Block largeIds = DictionaryBlock.create(10_000, dictionary, new int[1_000_000]);
        Block compactIds = DictionaryBlock.create(10_000, dictionary, new int[10_000]);
        for (boolean getGroupIds : new boolean[] {false, true}) {
            // run-length encoded, dictionary, and low-cardinality dictionary pages
            assertReleasedWhenDone(new Page(largeRle), new Page(compactRle), getGroupIds);
            assertReleasedWhenDone(new Page(largeIds), new Page(compactIds), getGroupIds);
            // the hash keeps the run-length encoded value along with the dictionary, so only the ids differ
            assertReleasedWhenDone(new Page(largeIds, compactRle), new Page(compactIds, compactRle), getGroupIds);
        }
    }

    private static void assertReleasedWhenDone(Page page, Page compactPage, boolean getGroupIds)
    {
        assertThat(estimatedSizeWhenDone(page, getGroupIds)).isEqualTo(estimatedSizeWhenDone(compactPage, getGroupIds));
    }

    private static long estimatedSizeWhenDone(Page page, boolean getGroupIds)
    {
        GroupByHash groupByHash = createFlatGroupByHash(page.getChannelCount(), NOOP);
        if (getGroupIds) {
            Work<int[]> work = groupByHash.getGroupIds(page);
            assertThat(work.process()).isTrue();
            work.getResult();
        }
        else {
            assertThat(groupByHash.addPage(page).process()).isTrue();
        }
        return groupByHash.getEstimatedSize();
    }

    private static GroupByHash createFlatGroupByHash(int bigintKeyCount, UpdateMemory updateMemory)
    {
        return new FlatGroupByHash(
                ImmutableList.copyOf(nCopies(bigintKeyCount, BIGINT)),
                false,
                1,
                true,
                new FlatHashStrategyCompiler(new TypeOperators(), new NullSafeHashCompiler(new TypeOperators())),
                updateMemory);
    }

    @Test
    public void testMemoryReservationYieldWithDictionary()
    {
        for (GroupByHashType groupByHashType : GroupByHashType.values()) {
            // Create a page with positionCount >> expected size of groupByHash
            int dictionaryLength = 10_000;
            int length = 20_000;
            int[] ids = IntStream.range(0, dictionaryLength).toArray();
            Block valuesBlock = DictionaryBlock.create(dictionaryLength, groupByHashType.createKeySequence(0, length), ids);
            int expectedRehash = switch (groupByHashType) {
                // the array of keys in the order of their group ids grows from 1024 to 16_384
                case DENSE -> 5;
                // the first hash table has 2048 slots and grows to 16_384
                case HASH -> 4;
                // grows from 16 to 16_384 slots
                case FLAT -> 10;
            };
            Page page = new Page(valuesBlock);
            AtomicInteger currentQuota = new AtomicInteger(0);
            AtomicInteger allowedQuota = new AtomicInteger(6);
            UpdateMemory updateMemory = () -> {
                if (currentQuota.get() < allowedQuota.get()) {
                    currentQuota.getAndIncrement();
                    return true;
                }
                return false;
            };
            int yields = 0;

            // test addPage
            GroupByHash groupByHash = groupByHashType.createGroupByHash(1, updateMemory);

            boolean finish = false;
            Work<?> addPageWork = groupByHash.addPage(page);
            while (!finish) {
                finish = addPageWork.process();
                if (!finish) {
                    assertThat(currentQuota.get()).isEqualTo(allowedQuota.get());
                    // assert if we are blocked, we are going to be blocked again without changing allowedQuota
                    assertThat(addPageWork.process()).isFalse();
                    assertThat(currentQuota.get()).isEqualTo(allowedQuota.get());
                    yields++;
                    allowedQuota.getAndAdd(6);
                }
            }

            // assert there is not anything missing
            assertThat(dictionaryLength).isEqualTo(groupByHash.getGroupCount());
            // assert we yield for every 3 rehashes
            // currentQuota is essentially the count we have successfully rehashed multiplied by 2 (as updateMemory is called twice per rehash)
            assertThat(currentQuota.get()).isEqualTo(2 * expectedRehash);
            assertThat(currentQuota.get() / 3 / 2).isEqualTo(yields);

            // test getGroupIds
            currentQuota.set(0);
            allowedQuota.set(6);
            yields = 0;
            groupByHash = groupByHashType.createGroupByHash(1, updateMemory);

            finish = false;
            Work<int[]> getGroupIdsWork = groupByHash.getGroupIds(page);
            while (!finish) {
                finish = getGroupIdsWork.process();
                if (!finish) {
                    assertThat(currentQuota.get()).isEqualTo(allowedQuota.get());
                    // assert if we are blocked, we are going to be blocked again without changing allowedQuota
                    assertThat(getGroupIdsWork.process()).isFalse();
                    assertThat(currentQuota.get()).isEqualTo(allowedQuota.get());
                    yields++;
                    allowedQuota.getAndAdd(6);
                }
            }

            // assert there is not anything missing
            assertThat(dictionaryLength).isEqualTo(groupByHash.getGroupCount());
            assertThat(dictionaryLength).isEqualTo(getGroupIdsWork.getResult().length);
            // assert we yield for every 3 rehashes
            // currentQuota is essentially the count we have successfully rehashed multiplied by 2 (as updateMemory is called twice per rehash)
            // rehash count is the same as above
            assertThat(currentQuota.get()).isEqualTo(2 * expectedRehash);
            assertThat(currentQuota.get() / 3 / 2).isEqualTo(yields);
        }
    }

    @Test
    public void testDictionaryNullFillsTable()
    {
        int positionCount = 20;
        int[] ids = IntStream.range(0, positionCount).toArray();
        int[] expectedGroupIds = IntStream.range(2, 2 + positionCount).toArray();
        for (GroupByHashType groupByHashType : GroupByHashType.values()) {
            // a hash table is created with room for the page that needs it, so only a later page can fill it
            Page firstPage = new Page(groupByHashType.createKeys(0L, 1L));
            // at some of these positions, null is the group that fills the table
            for (int nullPosition = 0; nullPosition < positionCount; nullPosition++) {
                Long[] values = LongStream.range(2, 2 + positionCount).boxed().toArray(Long[]::new);
                values[nullPosition] = null;
                Page page = new Page(DictionaryBlock.create(positionCount, groupByHashType.createKeys(values), ids));

                GroupByHash groupByHash = groupByHashType.createGroupByHash(1, NOOP);
                assertThat(groupByHash.addPage(firstPage).process()).isTrue();
                assertThat(groupByHash.addPage(page).process()).isTrue();
                assertThat(groupByHash.getGroupCount()).isEqualTo(2 + positionCount);

                groupByHash = groupByHashType.createGroupByHash(1, NOOP);
                assertThat(groupByHash.addPage(firstPage).process()).isTrue();
                Work<int[]> work = groupByHash.getGroupIds(page);
                assertThat(work.process()).isTrue();
                assertThat(work.getResult()).isEqualTo(expectedGroupIds);
            }
        }
    }

    @Test
    public void testLowCardinalityDictionariesGetGroupIds()
    {
        // The 24 possible dictionary combinations are within the low cardinality threshold
        testLowCardinalityDictionariesGetGroupIds(
                BIGINT,
                createLongsBlock(0L),
                BlockAssertions.createLongDictionaryBlock(0, 100, 2),
                BlockAssertions.createLongDictionaryBlock(0, 100, 3));
        // too many strings for each to have a slot
        testLowCardinalityDictionariesGetGroupIds(
                VARCHAR,
                createStringsBlock("longer than 12 bytes"),
                BlockAssertions.createStringDictionaryBlock(0, 100, 2),
                BlockAssertions.createStringDictionaryBlock(9, 100, 3));
    }

    private static void testLowCardinalityDictionariesGetGroupIds(Type type, Block value, Block dictionaryBlock, Block otherDictionaryBlock)
    {
        // Compare group ids results from page with dictionaries and RLE (processed via low cardinality work) and the same page processed normally
        GroupByHash groupByHash = createGroupByHash(
                TEST_SESSION,
                ImmutableList.of(type, type, type, type, type),
                false,
                100,
                new FlatHashStrategyCompiler(new TypeOperators(), new NullSafeHashCompiler(new TypeOperators())),
                NOOP);

        GroupByHash lowCardinalityGroupByHash = createGroupByHash(
                TEST_SESSION,
                ImmutableList.of(type, type, type, type, type),
                false,
                100,
                new FlatHashStrategyCompiler(new TypeOperators(), new NullSafeHashCompiler(new TypeOperators())),
                NOOP);
        Block rleBlock = RunLengthEncodedBlock.create(value, 100);
        Block flatSameValueBlock = value.copyPositions(new int[100], 0, 100);

        Page lowCardinalityPage = new Page(dictionaryBlock, dictionaryBlock, dictionaryBlock, otherDictionaryBlock, rleBlock);
        Page page = new Page(dictionaryBlock, dictionaryBlock, dictionaryBlock, otherDictionaryBlock, flatSameValueBlock);

        Work<int[]> lowCardinalityWork = lowCardinalityGroupByHash.getGroupIds(lowCardinalityPage);
        assertThat(lowCardinalityWork).isInstanceOf(FlatGroupByHash.GetLowCardinalityDictionaryGroupIdsWork.class);
        Work<int[]> work = groupByHash.getGroupIds(page);
        assertThat(work).isInstanceOf(FlatGroupByHash.GetNonDictionaryGroupIdsWork.class);

        lowCardinalityWork.process();
        work.process();

        assertThat(lowCardinalityGroupByHash.getGroupCount()).isEqualTo(groupByHash.getGroupCount());
        int[] lowCardinalityResults = lowCardinalityWork.getResult();
        int[] results = work.getResult();
        assertThat(lowCardinalityResults).isEqualTo(results);
    }

    @Test
    public void testLowCardinalityDictionariesProperGroupIdOrder()
    {
        GroupByHash groupByHash = createGroupByHash(
                TEST_SESSION,
                ImmutableList.of(BIGINT, BIGINT),
                false,
                100,
                new FlatHashStrategyCompiler(new TypeOperators(), new NullSafeHashCompiler(new TypeOperators())),
                NOOP);

        Block dictionary = new LongArrayBlock(2, Optional.empty(), new long[] {0, 1});
        int[] ids = new int[32];
        for (int i = 0; i < 16; i++) {
            ids[i] = 1;
        }
        Block block1 = DictionaryBlock.create(ids.length, dictionary, ids);
        Block block2 = DictionaryBlock.create(ids.length, dictionary, ids);

        Page page = new Page(block1, block2);

        Work<int[]> work = groupByHash.getGroupIds(page);
        assertThat(work).isInstanceOf(FlatGroupByHash.GetLowCardinalityDictionaryGroupIdsWork.class);

        work.process();
        int[] results = work.getResult();
        // Records with group id '0' should come before '1' despite being at the end of the block
        for (int i = 0; i < 16; i++) {
            assertThat(results[i]).isEqualTo(0);
        }
        for (int i = 16; i < 32; i++) {
            assertThat(results[i]).isEqualTo(1);
        }
    }

    @Test
    public void testLowCardinalityDictionariesAcrossPages()
    {
        Block first = createLongSequenceBlock(0, 10);
        Block second = createLongSequenceBlock(0, 7);
        Block changed = createLongSequenceBlock(5, 12);
        Block value = createLongsBlock(3L);
        Block changedValue = createLongsBlock(4L);
        List<Page> pages = ImmutableList.of(
                // only one entry of the first dictionary, so that the next page has combinations this one does not
                new Page(DictionaryBlock.create(300, first, new int[300]), dictionaryBlock(second, 300, 2), RunLengthEncodedBlock.create(value, 300)),
                // the same dictionaries, then one that changes
                new Page(dictionaryBlock(first, 1_000, 3), dictionaryBlock(second, 1_000, 4), RunLengthEncodedBlock.create(value, 1_000)),
                new Page(dictionaryBlock(first, 400, 5), dictionaryBlock(changed, 400, 6), RunLengthEncodedBlock.create(value, 400)),
                // the run-length encoded value changes
                new Page(dictionaryBlock(first, 400, 7), dictionaryBlock(changed, 400, 8), RunLengthEncodedBlock.create(changedValue, 400)),
                // channels switch between dictionary and run-length encoding
                new Page(RunLengthEncodedBlock.create(changedValue, 400), dictionaryBlock(changed, 400, 9), dictionaryBlock(first, 400, 10)),
                new Page(RunLengthEncodedBlock.create(changedValue, 300), dictionaryBlock(changed, 300, 11), dictionaryBlock(first, 300, 12)),
                new Page(dictionaryBlock(first, 300, 13), dictionaryBlock(second, 300, 14), RunLengthEncodedBlock.create(value, 300)));

        for (boolean getGroupIds : new boolean[] {false, true}) {
            // refuses each request to grow once, so that a work waits with some combinations of its page inserted
            AtomicInteger memoryUpdates = new AtomicInteger();
            GroupByHash groupByHash = createFlatGroupByHash(3, () -> memoryUpdates.getAndIncrement() % 3 != 0);
            GroupByHash expected = createFlatGroupByHash(3, NOOP);
            List<int[]> expectedGroupIds = new ArrayList<>();
            int waits = 0;
            for (Page page : pages) {
                Block[] flatBlocks = new Block[page.getChannelCount()];
                for (int channel = 0; channel < flatBlocks.length; channel++) {
                    flatBlocks[channel] = toFlatBlock(page.getBlock(channel));
                }
                Page flatPage = new Page(flatBlocks);

                // a copy that gets the page in reverse gives new combinations other group ids, which must not reach the original
                int positionCount = page.getPositionCount();
                int[] reversePositions = IntStream.range(0, positionCount).map(position -> positionCount - 1 - position).toArray();
                Work<int[]> copyWork = groupByHash.copy().getGroupIds(page.getPositions(reversePositions, 0, positionCount));
                assertThat(copyWork).isInstanceOf(FlatGroupByHash.GetLowCardinalityDictionaryGroupIdsWork.class);
                while (!copyWork.process()) {
                    // refused once for each time the copy grows
                }
                assertThat(copyWork.getResult()).isEqualTo(getGroupIds(expected.copy(), flatPage.getPositions(reversePositions, 0, positionCount)));

                Work<?> work = getGroupIds ? groupByHash.getGroupIds(page) : groupByHash.addPage(page);
                assertThat(work).isInstanceOf(getGroupIds ? FlatGroupByHash.GetLowCardinalityDictionaryGroupIdsWork.class : FlatGroupByHash.AddLowCardinalityDictionaryPageWork.class);
                while (!work.process()) {
                    waits++;
                }
                expectedGroupIds.add(getGroupIds(expected, flatPage));
                if (getGroupIds) {
                    assertThat(work.getResult()).isEqualTo(expectedGroupIds.getLast());
                }
                assertThat(groupByHash.getGroupCount()).isEqualTo(expected.getGroupCount());
            }
            assertThat(waits).isGreaterThan(3);
            for (int i = 0; i < pages.size(); i++) {
                assertThat(getGroupIds(groupByHash, pages.get(i))).isEqualTo(expectedGroupIds.get(i));
            }
        }
    }

    private static Block dictionaryBlock(Block dictionary, int positionCount, int seed)
    {
        Random random = new Random(seed);
        return DictionaryBlock.create(positionCount, dictionary, random.ints(positionCount, 0, dictionary.getPositionCount()).toArray());
    }

    private static Block toFlatBlock(Block block)
    {
        BlockBuilder blockBuilder = BIGINT.createFixedSizeBlockBuilder(block.getPositionCount());
        for (int position = 0; position < block.getPositionCount(); position++) {
            BIGINT.writeLong(blockBuilder, BIGINT.getLong(block, position));
        }
        return blockBuilder.build();
    }

    @Test
    public void testProperWorkTypesSelected()
    {
        Block bigintBlock = createLongsBlock(1, 2, 3, 4, 5, 6, 7, 8);
        Block bigintDictionaryBlock = BlockAssertions.createLongDictionaryBlock(0, 16, 2);
        Block bigintRleBlock = BlockAssertions.createRepeatedValuesBlock(42, 8);
        Block varcharBlock = BlockAssertions.createStringsBlock("1", "2", "3", "4", "5", "6", "7", "8");
        Block varcharDictionaryBlock = BlockAssertions.createStringDictionaryBlock(1, 16, 2);
        Block varcharRleBlock = RunLengthEncodedBlock.create(new VariableWidthBlock(1, Slices.EMPTY_SLICE, new int[] {0, 1}, Optional.empty()), 8);
        Block bigintBigDictionaryBlock = BlockAssertions.createLongDictionaryBlock(1, 16, 1000);
        Block bigintSmallDictionaryBlock = BlockAssertions.createLongDictionaryBlock(1, 500000, 2);
        Block bigintHugeDictionaryBlock = BlockAssertions.createLongDictionaryBlock(1, 500000, 66000); // Above Short.MAX_VALUE

        Page singleBigintPage = new Page(bigintBlock);
        assertGroupByHashWork(singleBigintPage, ImmutableList.of(BIGINT), LongGroupByHash.GetGroupIdsWork.class);
        Page singleBigintDictionaryPage = new Page(bigintDictionaryBlock);
        assertGroupByHashWork(singleBigintDictionaryPage, ImmutableList.of(BIGINT), LongGroupByHash.GetDictionaryGroupIdsWork.class);
        Page singleBigintRlePage = new Page(bigintRleBlock);
        assertGroupByHashWork(singleBigintRlePage, ImmutableList.of(BIGINT), LongGroupByHash.GetRunLengthEncodedGroupIdsWork.class);
        Page singleVarcharPage = new Page(varcharBlock);
        assertGroupByHashWork(singleVarcharPage, ImmutableList.of(VARCHAR), FlatGroupByHash.GetNonDictionaryGroupIdsWork.class);
        Page singleVarcharDictionaryPage = new Page(varcharDictionaryBlock);
        assertGroupByHashWork(singleVarcharDictionaryPage, ImmutableList.of(VARCHAR), FlatGroupByHash.GetDictionaryGroupIdsWork.class);
        Page singleVarcharRlePage = new Page(varcharRleBlock);
        assertGroupByHashWork(singleVarcharRlePage, ImmutableList.of(VARCHAR), FlatGroupByHash.GetRunLengthEncodedGroupIdsWork.class);

        Page lowCardinalityDictionaryPage = new Page(bigintDictionaryBlock, varcharDictionaryBlock);
        assertGroupByHashWork(lowCardinalityDictionaryPage, ImmutableList.of(BIGINT, VARCHAR), FlatGroupByHash.GetLowCardinalityDictionaryGroupIdsWork.class);
        Page lowCardinalityDictionaryAndRlePage = new Page(BlockAssertions.createRepeatedValuesBlock(42, 16), varcharDictionaryBlock);
        assertGroupByHashWork(lowCardinalityDictionaryAndRlePage, ImmutableList.of(BIGINT, VARCHAR), FlatGroupByHash.GetLowCardinalityDictionaryGroupIdsWork.class);
        Page highCardinalityDictionaryPage = new Page(bigintDictionaryBlock, bigintBigDictionaryBlock);
        assertGroupByHashWork(highCardinalityDictionaryPage, ImmutableList.of(BIGINT, VARCHAR), FlatGroupByHash.GetNonDictionaryGroupIdsWork.class);

        // Cardinality above Short.MAX_VALUE
        Page lowCardinalityHugeDictionaryPage = new Page(bigintSmallDictionaryBlock, bigintHugeDictionaryBlock);
        assertGroupByHashWork(lowCardinalityHugeDictionaryPage, ImmutableList.of(BIGINT, BIGINT), FlatGroupByHash.GetNonDictionaryGroupIdsWork.class);
    }

    private static void assertGroupByHashWork(Page page, List<Type> types, Class<?> clazz)
    {
        GroupByHash groupByHash = createGroupByHash(types, shouldCacheHashValue(false, types), 100, true, new FlatHashStrategyCompiler(new TypeOperators(), new NullSafeHashCompiler(new TypeOperators())), NOOP);
        Work<int[]> work = groupByHash.getGroupIds(page);
        // Compare by name since classes are private
        assertThat(work).isInstanceOf(clazz);
    }

    private static int[] getGroupIds(GroupByHash groupByHash, Page page)
    {
        Work<int[]> work = groupByHash.getGroupIds(page);
        work.process();
        int[] groupIds = work.getResult();
        return groupIds;
    }
}
