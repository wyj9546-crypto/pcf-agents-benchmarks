"""The visible SQLite catalogue, shared by the full Mapping Agent and the SQL control."""
import json
import sqlite3
import time
from contextlib import closing
from itertools import islice
from uuid import uuid4

QUERY = {'type': 'function', 'function': {'name': 'query_sql',
         'description': 'Run a read-only SQLite statement, or continue its result with next_cursor. '
                        'Rows follow SQL order. Default page_size is 30 and can be changed.',
         'parameters': {'type': 'object', 'properties': {
             'sql': {'type': 'string'}, 'cursor': {'type': 'string'}, 'page_size': {'type': 'integer', 'minimum': 1}
         }, 'additionalProperties': False}}}


VALUE_FIELDS = frozenset({'gwp', 'raw_impact_value', 'gwp_base', 'ef_point', 'ef_interval'})


def without_values(value):
    """A copy with every carbon value removed, for what is sent to a model."""
    if isinstance(value, dict):
        return {k: without_values(v) for k, v in value.items() if k not in VALUE_FIELDS}
    return [without_values(v) for v in value] if isinstance(value, list) else value


def visible_details(raw):
    row = json.loads(raw)
    row.pop('provenance', None)
    return json.dumps(without_values(row), ensure_ascii=False, separators=(',', ':'))


class Catalogue:
    """One ephemeral view, on the original file. Query paging preserves SQLite's row order."""

    preview_descriptions = True

    def __init__(self, path, deadline, *, timeout_error=TimeoutError, allowed_products=None):
        self.connection = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
        self.deadline = deadline
        self.timeout_error = timeout_error
        self.pages = {}
        self.serial = 0
        try:
            self.connection.create_function('visible_details', 1, visible_details, deterministic=True)
            # Give SQL the same source rows and descriptive fields as the full agent's tools.
            # Nothing is copied, indexed or written back to the physical library.
            scope = 'ei_' + uuid4().hex
            self.native_picklist = self.connection.execute("SELECT 1 FROM sqlite_master WHERE name='picklist' AND type='table'").fetchone() is not None
            base_table = 'picklist' if self.native_picklist else 'records'
            scope_filter = ''
            if allowed_products is not None:
                self.connection.create_function('in_product_scope', 1,
                    lambda name: (name or '').strip().lower() in allowed_products, deterministic=True)
                scope_filter = (' WHERE in_product_scope(reference_product_name)' if self.native_picklist
                                else ' AND in_product_scope(product)')
            if self.native_picklist:
                self.connection.execute(f'''CREATE TEMP VIEW "{scope}" AS SELECT *,
                    activity_uuid_product_uuid AS record_key, reference_product_name AS reference_product
                    FROM main.picklist{scope_filter}''')
            else:
                self.connection.execute(f'''
                CREATE TEMP VIEW "{scope}" AS
                SELECT key AS record_key, name AS activity_name, product AS reference_product,
                       geography, unit, activity_type, visible_details(payload) AS details
                FROM main.records WHERE database_name = 'ecoinvent'{scope_filter}
            ''')
            self.connection.execute(f'CREATE TEMP VIEW catalogue AS SELECT * FROM "{scope}"')
            self.connection.execute('PRAGMA query_only=ON')

            def read_view(action, name, column, database, source):
                if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE):
                    return sqlite3.SQLITE_OK
                if action == sqlite3.SQLITE_READ:
                    if database is None:  # Derived result, e.g. COUNT(*) over a CTE.
                        return sqlite3.SQLITE_OK
                    if database == 'temp' and (name == 'catalogue' or (name == scope and source == 'catalogue')):
                        return sqlite3.SQLITE_OK
                    if database == 'main' and name == base_table and source == scope:
                        return sqlite3.SQLITE_OK
                if action == sqlite3.SQLITE_PRAGMA and name.lower() == 'table_info' and (column or '').lower() == 'catalogue':
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY

            self.connection.set_authorizer(read_view)
            self.connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 5000)
        except BaseException:
            self.connection.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.pages.clear()
        self.connection.close()

    def query(self, sql=None, cursor=None, page_size=30):
        if time.monotonic() >= self.deadline:
            raise self.timeout_error()
        if (sql is None) == (cursor is None):
            raise ValueError('Supply a SQL statement or a cursor from an earlier page.')
        if type(page_size) is not int or page_size < 1:
            raise ValueError('page_size must be a positive integer.')
        try:
            if cursor is None:
                statement = self.connection.execute(sql)
                self.serial += 1
                cursor = str(self.serial)
                self.pages[cursor] = (statement, [])
            elif cursor not in self.pages:
                raise ValueError('Unknown or exhausted cursor.')
            statement, buffered = self.pages[cursor]
            columns = [col[0] for col in statement.description or ()]
            rows = buffered + list(islice(statement, page_size + 1 - len(buffered)))
            if len(rows) > page_size:
                self.pages[cursor] = (statement, [rows.pop()])
            else:
                del self.pages[cursor]
                statement.close()
                cursor = None
            # Binary SQL expressions are represented as hex in the JSON transport.
            encoded = [[v.hex() if isinstance(v, bytes) else v for v in r] for r in rows]
            if self.preview_descriptions and len(rows) > 5:
                # Protect record identity. Other text projections include aliased descriptions
                # and extracted JSON fields whose SQL result label can be arbitrary.
                identifiers = {'activity_uuid_product_uuid', 'record_key', 'activity_name', 'reference_product',
                               'reference_product_name', 'geography', 'unit', 'activity_type'}
                for index, name in enumerate(columns):
                    if name.casefold() not in identifiers:
                        for row, original in zip(encoded, rows):
                            value = original[index]
                            if isinstance(value, str) and len(value) > 600:
                                row[index] = value[:600] + '...[truncated]'
            return {'columns': columns, 'rows': encoded,
                    'next_cursor': cursor}
        except sqlite3.OperationalError:
            if time.monotonic() >= self.deadline:
                raise self.timeout_error()
            raise

    def selected_row(self, record_key):
        fields = 'reference_product' if self.native_picklist else 'activity_name, reference_product, geography, unit'
        with closing(self.connection.execute(
                f'SELECT {fields} FROM catalogue WHERE record_key = ?',
                (record_key,))) as statement:
            row = statement.fetchone()
            return dict(zip((col[0] for col in statement.description), row)) if row is not None else None
