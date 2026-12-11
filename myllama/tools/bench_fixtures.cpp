#include "tools/bench_fixtures.h"

namespace myllama {

const char * k_bench_prefix =
    "<start_of_turn>user\n"
    "You are a data quality reviewer for a data harmonization tool. A CSV file is being prepared for "
    "merging into a standard dataset. You will be shown one column at a time and must decide whether a "
    "human needs to review it.\n\n"
    "A column NEEDS REVIEW if any of these hold:\n"
    "- The header is ambiguous, abbreviated, misspelled, or does not describe the values.\n"
    "- Values mix formats (for example dates written as 2024-01-31 and 31/01/2024 in the same column).\n"
    "- Values mix units, currencies, or scales.\n"
    "- Values have the wrong type for the header (text in a numeric column, numbers in a name column).\n"
    "- Many values are empty, or placeholders like N/A, null, -, unknown.\n"
    "- Values look invalid for their meaning (malformed emails, impossible ages, bad country codes).\n\n"
    "A column does NOT need review if the header is clear and every value follows one consistent, valid "
    "format.\n\n"
    "File: customers_2024_q3.csv\nRows: 48\n"
    "Columns: customer_id, full_name, email, dob, signup_date, country, phone, amt, status, notes, age, zip\n\n"
    "First rows:\n"
    "C001,Anna Schmidt,anna.schmidt@example.com,1990-04-12,2024-07-01,DE,+49 30 1234567,120.50,active,,34,10115\n"
    "C002,Rahul Mehta,rahul.m@example,12/05/1988,2024-07-03,India,98450 12345,$99,Active,vip,36,560001\n"
    "C003,Li Wei,li.wei@example.cn,1979-11-30,07/04/2024,CN,+86 10 5555 0101,EUR 80,inactive,N/A,45,100000\n\n";

const char * k_bench_question =
    "Does this column need human review? Answer Yes or No.<end_of_turn>\n<start_of_turn>model\n";

const char * k_bench_items[] = {
    "Column: \"customer_id\"\nSample values: \"C001\", \"C002\", \"C003\", \"C004\", \"C005\", \"C006\"\nEmpty values: 0 of 48\nDistinct values: 48\n",
    "Column: \"full_name\"\nSample values: \"Anna Schmidt\", \"Rahul Mehta\", \"Li Wei\", \"Maria Garcia\", \"John Smith\"\nEmpty values: 0 of 48\nDistinct values: 48\n",
    "Column: \"email\"\nSample values: \"anna.schmidt@example.com\", \"rahul.m@example\", \"li.wei@example.cn\", \"maria@@example.com\", \"john.smith@example.com\"\nEmpty values: 3 of 48\nDistinct values: 45\n",
    "Column: \"dob\"\nSample values: \"1990-04-12\", \"12/05/1988\", \"1979-11-30\", \"03.02.1995\", \"1985-07-19\"\nEmpty values: 1 of 48\nDistinct values: 47\n",
    "Column: \"signup_date\"\nSample values: \"2024-07-01\", \"2024-07-03\", \"07/04/2024\", \"2024-07-09\", \"2024-07-12\"\nEmpty values: 0 of 48\nDistinct values: 30\n",
    "Column: \"country\"\nSample values: \"DE\", \"India\", \"CN\", \"ES\", \"US\", \"United Kingdom\", \"FR\"\nEmpty values: 2 of 48\nDistinct values: 11\n",
    "Column: \"phone\"\nSample values: \"+49 30 1234567\", \"98450 12345\", \"+86 10 5555 0101\", \"+34 91 123 4567\", \"555-0100\"\nEmpty values: 4 of 48\nDistinct values: 44\n",
    "Column: \"amt\"\nSample values: \"120.50\", \"$99\", \"EUR 80\", \"45.00\", \"1,200\", \"-\"\nEmpty values: 2 of 48\nDistinct values: 40\n",
    "Column: \"status\"\nSample values: \"active\", \"Active\", \"inactive\", \"ACTIVE\", \"pending\"\nEmpty values: 0 of 48\nDistinct values: 5\n",
    "Column: \"notes\"\nSample values: \"vip\", \"N/A\", \"call back\", \"null\", \"-\"\nEmpty values: 31 of 48\nDistinct values: 9\n",
    "Column: \"age\"\nSample values: \"34\", \"36\", \"45\", \"29\", \"212\", \"41\"\nEmpty values: 0 of 48\nDistinct values: 33\n",
    "Column: \"zip\"\nSample values: \"10115\", \"560001\", \"100000\", \"28001\", \"94105\", \"SW1A 1AA\"\nEmpty values: 1 of 48\nDistinct values: 46\n",
};

} // namespace myllama